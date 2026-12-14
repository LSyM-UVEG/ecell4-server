# Spatiocyte con hilos de C++

Implementación revisada: `std-thread-volume-reaction-v3` (`2.1.2+lsym.7.threads`). Compilar con
`python -B projects/engine/build.py --backend threads --build-dir .build/native`.
La variante canónica se conserva mediante `--backend canonical` (predeterminada
en el constructor independiente). El empaquetador del servidor recibe
explícitamente el wheel nativo que debe incorporar.

## Uso

En Python nativo: `world.set_num_threads(4)`, antes de ejecutar el simulador.
También se puede establecer `ECELL_SPATIOCYTE_THREADS=4` antes de arrancar el
ejecutable. El valor predeterminado es 1; se admiten enteros entre 1 y 256,
contando el hilo propietario. Los trabajadores se crean al primer trabajo
suficientemente grande, se reutilizan y se destruyen al liberar el mundo.

PowerShell:

```powershell
$env:ECELL_SPATIOCYTE_THREADS = '4'
.\Bin\E-Cell4-Engine.exe
```

Linux:

```sh
ECELL_SPATIOCYTE_THREADS=4 ./Bin/E-Cell4-Engine-linux-x86_64
```

`ThreadPool.hpp` solo utiliza C++14 estándar (`std::thread`, mutex, condition
variable y atomic). No depende de MPI, OpenMP, TBB, FastAPI, HTTP ni React.
`SurfaceNeighbors.hpp` distribuye el mismo cálculo de máscaras de vecinos que
usa la canónica optimizada; los puntos de
integración con el código mantenido están protegidos por `ECELL4_THREADS`.

## Alcance y conservación del algoritmo

La medición inicial encontró que la selección del vecino representaba alrededor
del 93 % del tiempo instrumentado de una difusión superficial de 4000 moléculas.
Esta variante prepara en paralelo las máscaras de vecinos de los pools 2D con
al menos 64 moléculas, sobre el espacio HCP vectorial incorporado.

1. El propietario obtiene los metadatos de dimensión de cada pool.
2. Los trabajadores solo leen el espacio y escriben elementos distintos del resultado.
   No llaman a Python, modifican el mundo ni consumen RNG.
3. Una barrera espera a todos los trabajadores antes de continuar.
4. El propietario selecciona el vecino y aplica movimientos y reacciones en el
   mismo orden que la canónica, conservando el orden de enumeración de vecinos.

Cada máscara ocupa dos bytes y conserva el orden original de los doce vecinos.
El kernel común está en `spatiocyte/SurfaceStencil.hpp`; la canónica se optimizó
y verificó primero en Windows y Linux. El backend solo cambia el despacho del
trabajo. Con un hilo no se crea un pool de trabajadores.

Solo se reutilizan máscaras si el pool y su ubicación tienen la misma elegibilidad
superficial: sus intercambios al difundir no cambian esa propiedad. Una sonda de
escrituras registra hasta 64 sitios durante cada reacción; descarta las máscaras
si cambia la elegibilidad, encuentra un pool desconocido o se desborda. Una
revisión independiente detecta cambios de topología periódica.

La difusión 3D prepara los doce vecinos en paralelo con al menos 4096 partículas
y más de un hilo. Las sumas ordenadas de canales de reacción se distribuyen por
parejas, a partir de 256 canales, y se reutilizan hasta que cambien las reglas,
las especies o alpha. Solo se cachea el `NetworkModel` concreto: los modelos
personalizados mantienen consultas en vivo. RNG, calendario y aplicación de
movimientos/reacciones siguen en el propietario CPU.

`ECELL_SPATIOCYTE_BULK=auto|off|force` controla las nuevas rutas 3D/reacción:
`auto` aplica los umbrales; `off` conserva su cálculo serial; `force` permite
probar lotes pequeños. No desactiva el backend superficial previo. Los umbrales
son heurísticos; el informe muestra también el coste de forzar lotes pequeños.
No implican aceleración en cualquier modelo. Véase
[el informe de esta versión](../../../../docs/spatiocyte-compute.md).

La canónica y un hilo utilizan ahora la misma representación. Comparar 1/2/4/8
hilos mide el efecto adicional de los trabajadores; la optimización común debe
compararse por separado con la versión anterior.

## Verificación y perfilado

`world.enable_profiling(True)` activa temporizadores; `world.profile()` devuelve
segundos y llamadas por fase; `world.reset_profile()` reinicia los contadores.
`step` incluye `walk`, y `walk` incluye copia, preparación, selección canónica,
movimientos y reacciones. No sumar fases anidadas. La selección preparada queda
en el resto de `walk`. Los temporizadores por operación añaden coste: medir
rendimiento con perfilado desactivado y repetir las mediciones.

```sh
python -B projects/engine/tests/benchmark_threads.py --output .build/profile.json
# Con el wheel canónico instalado:
python -B projects/engine/tests/verify_threads.py --reference .build/reference.json
# Con el wheel threads instalado, en la misma plataforma:
python -B projects/engine/tests/verify_threads.py --compare .build/reference.json --output .build/comparison.json
python -B projects/engine/tests/benchmark_scaling.py --output .build/scaling.json
python -B projects/engine/tests/test_native_runtime.py
python -B projects/engine/tests/test_spatiocyte_audit.py
```

La comparación usa 32 semillas en cinco casos: difusión 3D, difusión superficial,
reacción reversible en volumen y superficie, y decaimiento superficial. Comprueba
estados espaciales completos mediante SHA-256, recuentos, tiempo, continuación del
RNG, exclusión y conservación. Incluye MSD 3D frente a `6 D t` (tolerancia fijada
del 3 %) y supervivencia de primer orden frente a la binomial (cinco desviaciones
estándar). Son comprobaciones sobre estos casos, no una prueba universal.

Las pruebas de auditoría cubren también registro único de eventos, canales
competidores, estequiometría con capacidad insuficiente, ubicaciones de productos,
sitios aislados, colocación acotada, cambios de modelo, límites del RNG HDF5 y
equivalencia exacta del índice espacial con el algoritmo exhaustivo.

Los checkpoints registran backend, versión nativa, plataforma y número de hilos.
Se rechaza la recuperación con otro backend, versión o plataforma. La preparación
es efímera y no queda trabajo pendiente al capturar un estado; el número de hilos
puede cambiar entre ejecuciones del mismo backend. Conservar ejecutables antiguos
para continuar sus checkpoints. HDF5 admite ahora identificadores de versión
largos y sigue leyendo los registros fijos antiguos de 32 bytes.

La siguiente ampliación debe abordar las dependencias de difusión/reacción y sus
fronteras explícitamente. [CUDA](../cuda/README.md) ya dispone de una primera
adaptación híbrida para esa preparación de vecindades. `lsym.5` incorpora además
la corrección común del lector HDF5 para etiquetas locales de build; el algoritmo
de este backend `std-thread-surface-v2` permanece igual.

`lsym.6.threads` incorpora las [correcciones compartidas de consistencia](../../../../docs/spatiocyte-consistency.md):
colocación de productos, ubicación de partículas, registros y fronteras temporales.
Las comparaciones deben usar la canónica `lsym.6`, pues los casos corregidos
pueden cambiar respecto a versiones anteriores.
