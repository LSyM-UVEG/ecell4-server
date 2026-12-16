# Motor residente experimental v1

Este módulo ejecuta **difusión 3D, difusión superficial y aplicación de reacciones en CUDA**, manteniendo partículas, ocupación, reloj y aleatoriedad en la GPU entre observaciones. La API sigue separada del servidor HTTP. El [adaptador común](../../resident/resident_web.py) conecta EJECUTAR con CPU, std::thread, CUDA y el código experimental de [Metal](../../metal/). Los checkpoints nativos conservan su propio motor. Véase [el informe de integración](../../../../../docs/resident-webmetal-20261213.md).

```python
from lsym_resident import PreparedModel

# model, world y native_simulator son los objetos habituales de Spatiocyte,
# preparados a t=0. El módulo está incluido en los ejecutables Windows/Linux.
prepared = PreparedModel(model, world, native_simulator, geometry_threads=4)
with prepared.instantiate(native_simulator, seed=1000, backend="cuda") as sim:
    sim.run_until(0.05, blocks=0)
    print(sim.last_blocks, sim.counts())
    particles, xyz = sim.export_particles()
    checkpoint = sim.checkpoint()
    sim.run_until(0.10)
    sim.restore(checkpoint)
    sim.run_until(0.10)  # reproducción exacta dentro del mismo contrato
```

`backend="cpu", threads=1` selecciona la referencia del contrato residente y `threads=4` utiliza exclusivamente `std::thread`. La canónica original se conserva como referencia independiente. Para réplicas independientes se llama a `run_batch(simulators, until, lanes=256, host_threads=1)`. Un bloque CUDA procesa cada mundo. Con `host_threads=4` se reparte la preparación de descriptores entre hilos C++ sin alterar las prioridades de las reacciones.

El grupo de coordinadores se reutiliza entre observaciones y se limita al número de mundos. Un lote debe contener mundos distintos; los duplicados se rechazan antes de ejecutarlo. Cada mundo tiene un único propietario: no se ejecuta ni restaura desde dos llamadas externas simultáneas. Para ejecutar un script independiente se usa `E-Cell4-Engine-cuda.exe modelo_sim.py` (en Linux, `./E-Cell4-Engine-cuda-linux-x86_64 modelo_sim.py`). El nombre del script debe terminar en `sim.py`.

## Decisiones de ejecución

- Desde `20261214-filament-native`, la preparación de `CurvedFilament` y `FilamentPath` utiliza [C++17 y std::thread](ResidentFilament.hpp) en Windows y Linux. El cálculo se realiza en CPU antes de elegir el ejecutor de simulación. Se conserva la inserción serial en el mundo nativo y se resuelven los casos numéricos dudosos con el muestreador original. La caché de cada script guarda hasta cuatro geometrías de 4 MiB cada una. No almacena los mundos ni sus partículas.
- `ECELL_FILAMENT_THREADS` fija de 1 a 256 hilos para esta fase. El valor predeterminado es el menor entre cuatro y el número de procesadores lógicos disponibles. `ECELL_FILAMENT_BACKEND=python` permite repetir la preparación con el código anterior. Véanse [pruebas, límites y mediciones](../../../../../docs/filament-native-20261214.md).
- Datos planos de partículas y ocupación; geometría HCP de doce vecinos cargada una vez. No se devuelven vecinos a la CPU para resolver movimientos.
- Un controlador GPU elige los eventos y aplica las reacciones unimoleculares. Con un bloque el modelo y el calendario se alojan en memoria compartida. Con varios bloques cada uno conserva una copia del modelo inmutable y todos comparten un calendario en memoria global.
- La GPU construye un índice de especies y vacantes al empezar cada lanzamiento. Agrupa las ranuras de 256 en 256 y mantiene ocho máscaras de 32 bits por grupo completo. Las reacciones actualizan únicamente las entradas afectadas. La selección por rango y la reutilización del primer hueco siguen el orden de ranura de la referencia CPU.
- Cada grupo de 32 hilos compacta sus intentos o reintentos con una votación y una sola suma atómica si hay trabajo. La posición en la cola solo organiza el trabajo.
- Cada intento conserva un identificador lógico y un flujo Philox4x32-10. Su dirección, probabilidad y prioridad no dependen de la velocidad de un hilo, del bloque ni de los reintentos por conflicto.
- Un intento 3D ordinario protege origen y destino. En un posible reclutamiento protege también los doce vecinos del destino. En superficies de elegibilidad inmutable se precalcula una máscara de doce bits y se protegen solo origen y destino. Si la dimensión del soporte puede variar se mantienen las trece reservas y la lectura dinámica. Un `atomicMax` de 64 bits conserva la ronda más reciente y dentro de ella gana el índice lógico menor. La reserva inicial se combina con la generación del intento. Las barreras separan la reserva de la aplicación. Al agotarse el contador de ronda se limpia la tabla antes de reutilizarlo.
- El sorteo de aceptación se prepara junto con el destino, usando las mismas palabras Philox del intento. Se evita repetir Philox al aplicar el movimiento; los intentos que esperan no vuelven a sortear. La referencia CPU de un hilo aplica los intentos en orden lógico ascendente, con las identidades previamente capturadas, sin reservas atómicas.
- Entre observaciones el calendario queda en la GPU. El límite temporal se pasa como argumento del lanzamiento. Se reutilizan el flujo CUDA y el espacio de los descriptores. Para varias réplicas se actualizan los descriptores en cada llamada y se descargan todas las cabeceras juntas, aunque se hayan reordenado o sustituido mundos.
- Los intentos aceptados tienen conjuntos de lectura/escritura disjuntos. Su ejecución equivale a un orden serial de esos mismos intentos. Un reactante consumido se reconoce por su identificador; un producto nuevo no hereda un intento pendiente.
- Los eventos unimoleculares utilizan el método directo de Gillespie. Es la ley de los exponentiales competidores, con redistribución tras cambios de propensión. No reproduce la cinta GSL de la canónica; esa comparación requiere equivalencia estadística.
- Una especie creada por primera vez registra su reloj en el instante de nacimiento. Las observaciones conservan los pasos parciales y el reinicio de los relojes de difusión.
- No se añaden fuerzas, relajación PBD, pasos temporales mayores ni aproximaciones cinéticas para obtener velocidad. No se usa `fast-math` ni contracción FMA.

## Alcance y límites

La conversión admite un único espacio HCP estático a tiempo cero, dimensiones 2/3 y hasta 30 especies con nombre y 64 canales. Admite A→0, A→B, A→B+C, A+B→0/C, adsorción sobre estructuras fijas y desorción. También admite el reclutamiento A(3D)+B(2D)→2B(2D) si existe una vacante superficial vecina. El modelo mixto de pruebas se conserva completo, incluida su membrana curva y los obstáculos inmóviles.

Se rechazan A+B→C+D fuera de ese caso específico, productos estructurales, estructuras móviles, múltiples espacios y valores cinéticos inválidos. El argumento `periodic` debe describir la geometría suministrada y la geometría convertida se contrasta con vecinos del mundo nativo. Los casos de pared reflectante también se comprueban directamente en el ejecutor plano.

### Fuentes de orden cero

En Windows y Linux, `resident-experimental-v1-source1` incorpora `∅ → A`, `∅ → 5B` y lotes de productos distintos en soportes fijos. El adaptador calcula una sola vez la tasa de cada canal como `k × world.volume()`, igual que la canónica incluso para productos superficiales. El controlador de eventos del propio kernel CUDA mantiene el siguiente intento entre observaciones, compara su tiempo con los de difusión y reacción, elige el canal y coloca sus productos. CPU y `std::thread` comparten esas reglas en C++.

Antes de modificar el estado se comprueba la capacidad de todos los soportes del lote. La selección de vacantes es uniforme sin reposición. Tras 16 intentos fallidos de muestreo se elige un rango uniforme entre las vacantes restantes del soporte. Si el lote no cabe se registra el rechazo y se conserva la siguiente llegada. La elección nunca depende del orden de llegada de los hilos.

Los contadores de Philox para el reloj y para la elección y colocación del lote son independientes del calendario de difusión. En mundos con fuentes el checkpoint incluye un reloj de 24 bytes con el número de intentos, el de rechazos y el tiempo del siguiente intento, protegido por una huella que también cubre el modelo y el estado. Los mundos sin fuentes omiten esta tabla y este reloj. Véanse el [protocolo](../../../../../docs/cuda-sources-protocol-20261216.md) y los [resultados](../../../../../docs/cuda-sources-20261216.md).

El ejecutor residente puede repartir **un mundo entre varios bloques**. Con `blocks=0` se considera la especie móvil más numerosa al inicio de cada intervalo. Para el reclutamiento de superficie se suma la población móvil de todas las especies, porque los contactos redistribuyen las moléculas entre volumen, membrana y complejos. Se solicitan 1, 8, 16 o 32 bloques a partir de 0, 1024, 2048 o 4096 partículas respectivamente, con el límite de multiprocesadores y ocupación cooperativa del dispositivo. Los lotes y las tarjetas sin lanzamiento cooperativo usan un bloque por mundo. La heurística se midió en una RTX 4070 con `lanes=256`. Es independiente de la selección de ejecutor en la web. Para el modelo MinDE con sitios de superficie explícitos se debe seleccionar **CUDA** en **EJECUTAR**. El modo automático conserva la canónica en ese modelo.

En opt4, cuando hay un hilo por ranura, la propuesta inicial se conserva localmente hasta comprobar la reserva. Se guarda en la cola solo si hay conflicto. El primer warp puede resolver colas de hasta 32 reintentos sin reunir a todos los bloques en cada ronda. Se conservan las prioridades por ranura, las reservas del vecindario y los sorteos de Philox. Para reproducir las medidas y verificar los resultados, véase el [perfil de CUDA y las pruebas de opt4](../../../../../docs/cuda-walk-20261214.md).

Para comparar ejecuciones, `blocks=1` fuerza un solo bloque y `blocks=8` solicita exactamente ocho bloques. Se rechazan solicitudes cooperativas sobre CPU, lotes de varios mundos o por encima del límite de residencia. `sim.last_blocks` indica el último reparto utilizado y vale cero en CPU o antes de la primera ejecución. El controlador sigue aplicando los eventos unimoleculares en orden. Los bloques cooperan en difusión, reacciones de encuentro, reservas, compactación y recuentos. Solo vuelven a la cola los intentos que encontraron conflictos.

La preparación de la red HCP usa C++ con `geometry_threads` hilos de la biblioteca estándar como máximo. Este parámetro es independiente de los hilos del ejecutor CPU y de los bloques CUDA. La carga de soportes, la ordenación por identificador y la validación de la ocupación también se realizan en C++. `sim.export_particles()` devuelve dos arrays NumPy independientes del motor, uno de registros vivos con campos `site`, `species` e `id`, y otro de posiciones XYZ de tipo `float64` y forma `(N, 3)`. Ambos conservan el orden de las ranuras. `prepared.names[species]` proporciona el nombre. Para obtener también los sitios vacíos y el mapa de ocupación se mantiene `snapshot()`.

El adaptador web agrupa de 1 a 256 observaciones de recuentos con `sim.sample_counts(times)`. C++ valida todos los tiempos antes de avanzar y devuelve una matriz en el orden de `prepared.names`. Cada instante conserva su avance físico, incluidos los pasos parciales y los límites de cuadros que no coinciden con un recuento. Cada observación CUDA sigue requiriendo un lanzamiento y su cabecera de estado. Las partículas se descargan al pedir posiciones o un checkpoint. Los observadores incompatibles requieren el motor nativo. Pedir CUDA sin controlador NVIDIA produce un error explícito.

Los checkpoints verifican versión, plataforma, ejecutor, geometría, ocupación, identificadores, recuentos y calendario antes de restaurar. No se promete continuación exacta entre plataformas, aunque los casos comprobados coincidan, ni con checkpoints de la canónica.

## Calendario de eventos en CUDA

En `resident-experimental-v1-opt5` el primer warp compara los tiempos de hasta 32 especies y conserva el desempate por menor índice. Prepara los logaritmos de los sorteos de reloj por número de evento. El controlador conserva la decisión entre reacción y difusión y el orden de las operaciones de coma flotante. Las propensiones se vuelven a sumar cuando una reacción puede haber cambiado la población. Los pasos parciales y los eventos consecutivos mantienen la ruta escalar.

El estado auxiliar se reconstruye al iniciar cada lanzamiento. Se conserva el formato de checkpoint v1. Véanse el [perfil, los controles de regresión y las instrucciones de reproducción](../../../../../docs/cuda-calendar-20261214.md).

## Reintentos locales en CUDA

En `resident-experimental-v1-opt6`, una única propuesta pendiente se aplica directamente. Un warp resuelve hasta 32 reintentos. Si caben en un bloque, los demás bloques pueden esperar al siguiente evento sin participar en cada ronda. El índice original de la partícula determina quién gana cada conflicto. El orden de llegada de los hilos a la cola carece de efecto sobre el resultado. Se conservan las reservas de 64 bits, el vecindario de cada reacción y los checkpoints v1. Véanse el [perfil de reintentos y las pruebas de opt6](../../../../../docs/cuda-reservations-20261214.md).

## Pasos completos en un bloque CUDA

En `resident-experimental-v1-opt7` el primer bloque puede encadenar pasos de difusión y reacciones sin despertar a toda la rejilla en cada evento. La especie elegida debe caber en el bloque y tener como máximo 256 partículas. El índice abarca hasta 8.192 ranuras. Las reacciones invalidan las listas locales aunque el recuento final de la especie se mantenga. Cada lanzamiento reconstruye el índice a partir de las ranuras, también al reanudar un checkpoint v1.

La ruta cooperativa general atiende los pasos mayores y los bloques de más de 512 hilos. Los lotes de mundos independientes siguen usando un bloque por mundo. Véanse la [medición frente a opt6 y las comprobaciones de opt7](../../../../../docs/cuda-local-walk-20261214.md).

## Poblaciones grandes en CUDA

En `resident-experimental-v1-opt8`, cuando un solo mundo supera las 8.192 partículas móviles de referencia y estas ocupan al menos una cuarta parte de las ranuras, la selección automática intenta cubrir todas las ranuras con un hilo por ranura. La referencia es la especie móvil más numerosa o el total móvil si hay reclutamiento. Se consulta la ocupación real de los kernels cooperativos. Si la rejilla ampliada no cabe, se limita su tamaño a un bloque por multiprocesador y a la capacidad disponible. Se respetan los tamaños explícitos y se mantiene un bloque por mundo en los lotes.

Al recorrer más ranuras que hilos, el primer pase cooperativo congela la pertenencia a la especie en una máscara de 32 bits por grupo de 32 ranuras. Las reacciones posteriores pueden modificar el índice vivo sin alterar la lista de intentos pendientes. Se reutiliza el espacio de las colas. El orden de resolución sigue dependiendo de la ranura original y la selección por rango omite grupos completos sin cambiar el sorteo. Los checkpoints v1 conservan su formato.

Véanse el [protocolo](../../../../../docs/cuda-large-walk-protocol.json) y la [comparación de opt8 con opt7](../../../../../docs/cuda-large-walk-20261214.md).

En `resident-experimental-v1-opt10`, CUDA selecciona automáticamente un kernel cooperativo de difusión cuando el modelo carece de reglas y todas sus especies móviles se desplazan en 3D. Admite partículas inmóviles y varios relojes de difusión. Cada bloque calcula los mismos eventos y solo el primero publica el calendario. Los modelos con reacciones, incluso si una regla carece de reactivos en ese instante, mantienen el planificador general. Los lotes y los lanzamientos de un bloque conservan su ejecución anterior. Véanse las [mediciones y pruebas de opt10](../../../../../docs/cuda-diffusion-20261214.md).

## Reacciones individuales bloqueadas en CUDA

En `resident-experimental-v1-opt9`, si solo hay una molécula A y falla su conversión en B porque no queda un sitio compatible, la GPU puede anticipar hasta 32 relojes y elecciones de canal en paralelo. Se aplica únicamente a A → B con especies distintas. Cualquier otra molécula de A podría tener un vecino libre, así que para dos o más se conserva la búsqueda individual.

El primer hilo aplica en orden los tiempos de la secuencia de rechazos. Cada intento conserva su identificador Philox y su redondeo. La secuencia termina antes del siguiente canal, de la siguiente difusión o al alcanzar el límite de observación. En caso de empate la difusión mantiene la prioridad. Los datos anticipados no se incluyen en el checkpoint porque se deducen del contador de eventos. Los checkpoints exactos siguen asociados al ejecutable que los escribió.

El [informe de opt9](../../../../../docs/cuda-wt-20261214.md) detalla las mediciones de `spatiocyte_wt`, los controles y los límites.

## Construcción y validación

`build.py --ptx --nvcc RUTA` regenera PTX y su manifiesto de hashes con CUDA 12.8; en Windows se ejecuta en el entorno MSVC 14.44. Linux compila el mismo C++ con GCC y utiliza ese PTX versionado. Los temporales permanecen en `.build/resident/`. Se usa la API dinámica del controlador: no se añade una dependencia de `cudart.dll`.

`package.py` corresponde al paquete histórico de la API aislada. Para la integración web, utilizar `projects/server/build.py` o `projects/server/build_macos.py`. En Windows y Linux, `scripts/rebuild_engine.py --resident-library` permite actualizar la extensión ya instalada y los módulos Python conservando el cargador y las bibliotecas nativas.

El protocolo está en [`docs/spatiocyte-resident-protocol.json`](../../../../../docs/spatiocyte-resident-protocol.json). Incluye invariantes, pruebas adversarias, cambios de hilos/tamaño de bloque, continuación de checkpoints, física analítica y 8.192 semillas del modelo mixto. La prueba estadística exige intervalos completos dentro de márgenes prefijados; un resultado no significativo no basta. Véase el informe de resultados en [`docs/spatiocyte-resident.md`](../../../../../docs/spatiocyte-resident.md).

Las revisiones opt1, opt2, opt3 y opt3b conservan el contrato de checkpoint v1. El contador diagnóstico `rounds` depende del planificador y queda fuera del estado físico y del RNG. Véanse la [comparación con pSpatiocyte](../../../../../docs/spatiocyte-resident-optimization.md) y el [estudio de bloques cooperativos y conversiones nativas](../../../../../docs/spatiocyte-resident-grid.md). Véanse también las [mediciones y pruebas de opt3](../../../../../docs/spatiocyte-resident-opt3.md).

Referencias: [Random123](https://github.com/DEShawResearch/random123), [guía de buenas prácticas CUDA](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html) y [GPU Gems: detección paralela de colisiones](https://developer.nvidia.com/gpugems/gpugems3/part-v-physics-simulation/chapter-32-broad-phase-collision-detection-cuda). Se aprovechan organización de datos, máscaras, compactación y separación de fases; la física de PBD/PhysX no sustituye la cinética de reacción-difusión.
