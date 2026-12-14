# Spatiocyte CUDA: cuda-volume-reaction-v2

Versión `2.1.2+lsym.7.cuda1`, backend híbrido para GPU NVIDIA. CUDA prepara las
máscaras superficiales, vecinos 3D y umbrales ordenados de aceptación de reacciones.
El generador aleatorio, los movimientos, la aplicación de reacciones y el calendario siguen
bajo control de un único propietario CPU. No es todavía una simulación íntegra en
GPU. Conserva la canónica y el backend `std::thread` como variantes independientes.

## Compilar y ejecutar

```sh
python -B projects/engine/build.py --backend cuda --build-dir .build/native-cuda --install
```

Python 3.11 y las dependencias nativas descritas en `../../README.md`. En Windows,
usar el entorno de Visual Studio y `--prefix` para GSL/HDF5/Boost. El PTX compilado
está incorporado y versionado: no se necesita instalar CUDA Toolkit para compilar
el host ni para ejecutar. Sí se necesita un controlador NVIDIA que pueda cargar
PTX 8.7 generado con CUDA 12.8 y una GPU de capacidad de cómputo >= 5.2.
La validación de hardware real de esta entrega figura en el informe del proyecto.

```powershell
$env:ECELL_SPATIOCYTE_CUDA = 'required'
$env:CUDA_CACHE_PATH = "$PWD\.build\cuda-cache"
.\Bin\E-Cell4-Engine.exe
```

```sh
ECELL_SPATIOCYTE_CUDA=required CUDA_CACHE_PATH="$PWD/.build/cuda-cache" ./Bin/E-Cell4-Engine-linux-x86_64
```

Crear previamente la carpeta de caché. Los empaquetadores raíz permiten seleccionar
`ECELL_NATIVE_BACKEND=cuda`; `build.py` mantiene `canonical` por defecto.
El empaquetador del servidor recibe explícitamente el wheel que debe incorporar.

- `ECELL_SPATIOCYTE_CUDA=auto` (predeterminado): inicialización perezosa; un fallo
  desactiva CUDA para ese mundo, avisa por stderr y usa CPU. No reintenta cada paso.
- `required`: inicializa y comprueba la GPU al construir el mundo; cualquier fallo
  se propaga. Exige disponibilidad, aunque los modelos no elegibles siguen usando CPU.
- `off`: no carga el controlador y usa la ruta CPU.
- `ECELL_SPATIOCYTE_CUDA_DEVICE=0`: ordinal de la GPU, antes de construir el mundo.
- `ECELL_SPATIOCYTE_THREADS=4`: hilos estándar para la alternativa CPU.
- `ECELL_SPATIOCYTE_BULK=auto|off|force`: nuevas rutas 3D/reacción. `auto` usa
  CUDA desde 8192 partículas por pool o 1024 canales; `force` ejecuta también
  lotes pequeños para validación; `off` desactiva estas dos rutas por lotes.
  La ruta superficial mantiene su umbral de 512 partículas. El modo automático
  3D requiere más de un hilo configurado; los lotes intermedios usan std::thread.

En Python: `world.set_cuda_mode('required')`, `world.cuda_status()`. El estado
informa del dispositivo, error, lotes y filas realmente calculados, bytes y cargas
completas/incrementales. `ready` solo acredita inicialización; comprobar `batches>0`
para demostrar uso superficial. `volume_batches` y `reaction_batches` acreditan
las nuevas rutas, junto con `volume_rows` y `reaction_channels`. Cambiar modo
libera la copia GPU y reinicia sus contadores.
El mundo tiene un solo propietario; no se permite modificarlo simultáneamente.

## Decisiones

`surface.cu` usa enteros y máscaras de 16 bits para superficie; en 3D devuelve
doce coordenadas de 64 bits en orden canónico. Un hilo GPU calcula cada fila.
La CPU selecciona y aplica el vecino en su orden original. Las máscaras se
invalidan solo cuando las escrituras de una reacción cambian la elegibilidad,
o cuando no puede demostrarse su conservación.

Los canales de reacción se almacenan en CSR. Un hilo GPU recorre cada pareja
en orden, con dos multiplicaciones `__dmul_rn` y una suma `__dadd_rn` por canal,
sin FMA ni reducción paralela. Se conserva `(k*factor)*alpha` y la acumulación
canónica. La CPU compara el mismo sorteo con esos umbrales y aplica la reacción.
Una revisión de `NetworkModel` invalida reglas y factores. No se cachean modelos
personalizados. Esta etapa acelera cálculo preparatorio y evita repetir consultas;
no paraleliza todavía las escrituras de partículas ni sus conflictos.

La malla de elegibilidad permanece en GPU. El host registra escrituras en un
journal acotado a 65536 coordenadas; su saturación fuerza una carga completa.
Solo se transfieren cambios de elegibilidad: un salto ordinario sobre la misma
superficie no altera esos bits. Las coordenadas repetidas se deduplican al consultar
el estado final. Cambios de metadatos, espacio, reinicio o un segundo consumidor
invalidan la copia. Se conservan buffers entre lotes y se transfieren 8 bytes de
coordenada y 2 de resultado por molécula elegible.

Se usa CUDA Driver API con carga dinámica (`nvcuda.dll` del sistema o
`libcuda.so.1`), un contexto privado por mundo y restauración del contexto del
llamante. No se distribuye cudart ni se requiere NVRTC. Los fallos suceden en la
fase de lectura, antes de consumir RNG o modificar el mundo, permitiendo repetir
esa preparación en CPU. Un fallo en modo `required` aborta y debe tratarse como
error de la ejecución: no se promete reanudar el mismo objeto tras la excepción.

Se eligió CUDA frente a shaders por el soporte NVIDIA, las herramientas de
validación y el acceso directo a cálculo/memoria. No se usa WebGPU, MPI ni PhysX.
De gráficos/partículas se aplican datos contiguos, estado residente, trabajo por
lotes y separación de lectura y escritura. PBD modifica posiciones para satisfacer
restricciones; introducirlo aquí cambiaría el proceso estocástico. Las vecindades
HCP ya son directas, por lo que un BVH o ray tracing no aporta a este kernel.

## PTX y pruebas

Regenerar `SurfacePtx.hpp` y `ptx.json` con `generate_ptx.py --nvcc RUTA`, CUDA
12.8 y un compilador host compatible (MSVC 14.44 utilizado en Windows). El build
rechaza imágenes cuyo SHA-256 no corresponde a `surface.cu` y al header generado.
No se aceptan cambios en `.cu` sin regeneración.

Construir `lsym-cuda-test` con CMake en la misma carpeta nativa. Compara las
máscaras contra la implementación CPU en todos los sitios, incluidos bordes,
mutaciones, saturación del journal, cambios de metadatos y reinicio del espacio.
Ejecutar `tests/test_cuda.py` con `CUDA_TEST_DEVICE=1` para incluir la prueba real
GPU/checkpoint. Sin GPU verifica controles y fallback, y omite explícitamente esa
prueba. `tests/verify_threads.py` compara estados completos y RNG contra una
referencia canónica; con `ECELL_SPATIOCYTE_CUDA=required` exige lotes GPU en los
casos de superficie. No basta con que una simulación termine sin error.

Los checkpoints identifican build, plataforma y `cuda-volume-reaction-v2`. La copia GPU no
se guarda; se reconstruye desde el estado canónico. Conservar los ejecutables
anteriores para sus checkpoints. La versión `lsym.6.cuda1` hereda las correcciones
científicas de la canónica `lsym.6`, documentadas en
[`spatiocyte-consistency.md`](../../../../docs/spatiocyte-consistency.md).
Las comparaciones no permiten afirmar equivalencia para todo modelo posible.

El [modelo corto mixto](../../../../docs/spatiocyte-short-test.md) combina volumen,
membrana, reacciones competidoras y checkpoints; compara instalaciones canónica,
std::thread y CUDA independientes, con GPU obligatoria y varias semillas.

La futura ejecución completa en GPU necesita propuestas de movimientos/reacciones,
resolución de conflictos, un contrato de RNG y pruebas nuevas de equilibrio y
cinética. Alterar el orden de aceptación puede cambiar la dinámica aunque los
recuentos parezcan similares. Esta entrega fija una referencia comprobable para
esa fase; no atribuye a GPU el trabajo que aún realiza CPU.
