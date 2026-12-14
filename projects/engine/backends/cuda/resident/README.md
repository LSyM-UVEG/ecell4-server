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

Se rechazan orden cero, A+B→C+D fuera de ese caso específico, productos estructurales, estructuras móviles, múltiples espacios y valores cinéticos inválidos. El argumento `periodic` debe describir la geometría suministrada; la geometría convertida se contrasta con vecinos del mundo nativo. Los casos de pared reflectante también se comprueban directamente en el ejecutor plano.

La implementación `resident-experimental-v1-opt3b` puede repartir **un mundo entre varios bloques**. Con `blocks=0` se considera la especie móvil más numerosa al inicio de cada intervalo. Para el reclutamiento de superficie se suma la población móvil de todas las especies, porque los contactos redistribuyen las moléculas entre volumen, membrana y complejos. Se solicitan 1, 8, 16 o 32 bloques a partir de 0, 1024, 2048 o 4096 partículas respectivamente, con el límite de multiprocesadores y ocupación cooperativa del dispositivo. Los lotes y las tarjetas sin lanzamiento cooperativo usan un bloque por mundo. La heurística se midió en una RTX 4070 con `lanes=256`. Es independiente de la selección de ejecutor en la web. Para el modelo MinDE con sitios de superficie explícitos se debe seleccionar **CUDA** en **EJECUTAR**. El modo automático conserva la canónica en ese modelo.

Para comparar ejecuciones, `blocks=1` fuerza un solo bloque y `blocks=8` solicita exactamente ocho bloques. Se rechazan solicitudes cooperativas sobre CPU, lotes de varios mundos o por encima del límite de residencia. `sim.last_blocks` indica el último reparto utilizado y vale cero en CPU o antes de la primera ejecución. El controlador sigue aplicando los eventos unimoleculares en orden. Los bloques cooperan en difusión, reacciones de encuentro, reservas, compactación y recuentos. Solo vuelven a la cola los intentos que encontraron conflictos.

La preparación de la red HCP usa C++ con `geometry_threads` hilos de la biblioteca estándar como máximo. Este parámetro es independiente de los hilos del ejecutor CPU y de los bloques CUDA. La carga de soportes, la ordenación por identificador y la validación de la ocupación también se realizan en C++. `sim.export_particles()` devuelve dos arrays NumPy independientes del motor, uno de registros vivos con campos `site`, `species` e `id`, y otro de posiciones XYZ de tipo `float64` y forma `(N, 3)`. Ambos conservan el orden de las ranuras. `prepared.names[species]` proporciona el nombre. Para obtener también los sitios vacíos y el mapa de ocupación se mantiene `snapshot()`.

El adaptador web agrupa de 1 a 256 observaciones de recuentos con `sim.sample_counts(times)`. C++ valida todos los tiempos antes de avanzar y devuelve una matriz en el orden de `prepared.names`. Cada instante conserva su avance físico, incluidos los pasos parciales y los límites de cuadros que no coinciden con un recuento. Cada observación CUDA sigue requiriendo un lanzamiento y su cabecera de estado. Las partículas se descargan al pedir posiciones o un checkpoint. Los observadores incompatibles requieren el motor nativo. Pedir CUDA sin controlador NVIDIA produce un error explícito.

Los checkpoints verifican versión, plataforma, ejecutor, geometría, ocupación, identificadores, recuentos y calendario antes de restaurar. No se promete continuación exacta entre plataformas, aunque los casos comprobados coincidan, ni con checkpoints de la canónica.

## Construcción y validación

`build.py --ptx --nvcc RUTA` regenera PTX y su manifiesto de hashes con CUDA 12.8; en Windows se ejecuta en el entorno MSVC 14.44. Linux compila el mismo C++ con GCC y utiliza ese PTX versionado. Los temporales permanecen en `.build/resident/`. Se usa la API dinámica del controlador: no se añade una dependencia de `cudart.dll`.

`package.py` corresponde al paquete histórico de la API aislada. Para la integración web, utilizar `projects/server/build.py` o `projects/server/build_macos.py`. En Windows y Linux, `scripts/rebuild_engine.py --resident-library` permite actualizar la extensión ya instalada y los módulos Python conservando el cargador y las bibliotecas nativas.

El protocolo está en [`docs/spatiocyte-resident-protocol.json`](../../../../../docs/spatiocyte-resident-protocol.json). Incluye invariantes, pruebas adversarias, cambios de hilos/tamaño de bloque, continuación de checkpoints, física analítica y 8.192 semillas del modelo mixto. La prueba estadística exige intervalos completos dentro de márgenes prefijados; un resultado no significativo no basta. Véase el informe de resultados en [`docs/spatiocyte-resident.md`](../../../../../docs/spatiocyte-resident.md).

Las revisiones opt1, opt2, opt3 y opt3b conservan el contrato de checkpoint v1. El contador diagnóstico `rounds` depende del planificador y queda fuera del estado físico y del RNG. Véanse la [comparación con pSpatiocyte](../../../../../docs/spatiocyte-resident-optimization.md) y el [estudio de bloques cooperativos y conversiones nativas](../../../../../docs/spatiocyte-resident-grid.md). Véanse también las [mediciones y pruebas de opt3](../../../../../docs/spatiocyte-resident-opt3.md).

Referencias: [Random123](https://github.com/DEShawResearch/random123), [guía de buenas prácticas CUDA](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html) y [GPU Gems: detección paralela de colisiones](https://developer.nvidia.com/gpugems/gpugems3/part-v-physics-simulation/chapter-32-broad-phase-collision-detection-cuda). Se aprovechan organización de datos, máscaras, compactación y separación de fases; la física de PBD/PhysX no sustituye la cinética de reacción-difusión.
