# Reproducible Spatiocyte builds

## Tres variantes del proyecto

- **Canónica:** `src/ecell4_base/`, referencia actualmente serial, basada en el
  Spatiocyte oficial de E-Cell con nuestras modificaciones mantenidas en SVN.
- **Multihilo CPU:** `backends/threads/`, implementación revisada con `std::thread`
  para preparar vecindades 2D/3D y umbrales de reacción, seleccionable al compilar.
- **CUDA** en `backends/cuda/` tiene dos rutas. La nativa prepara vecindades y
  umbrales en GPU y mantiene el orden canónico en CPU. El [motor residente](backends/cuda/resident/README.md)
  ejecuta también la difusión, las reacciones y el generador Philox en GPU.

### Captura superficial en unidades físicas

En Windows y Linux, `simulation.surface_capture_distance` es opcional. Para el
proyecto del editor se expresa en µm. Por ejemplo, `0.05` fija 50 nm entre
centros tanto con radio de vóxel de 25 nm como de 12,5 nm. Dentro de Python
se llama a `world.set_surface_capture_distance(0.05)` antes de construir el
simulador. La propiedad requiere una red HCP y una membrana fija compartida.
Omitirla conserva el vecino inmediato, la trayectoria y el consumo de números
aleatorios de esa ruta. En un checkpoint exacto se conserva la identidad del
motor, el alcance y la configuración de muestreo.

El alcance es independiente del radio. La discretización de los sitios y la
liberación de productos siguen dependiendo de la red. Las pruebas cortas de
BIND y REMOVE no superan el contraste entre radios. Consultar el
[informe de equivalencia](../../docs/surface-capture-20261216.md) antes de
transferir un modelo entre resoluciones.

La [batería de diez simulaciones independientes de MinDE](../../docs/resident-diversity-20261214.md)
se ejecuta desde la raíz con `python -B projects/engine/tests/run_resident_diversity.py`.
Añadir `--full` para contrastar las medias con la canónica y medir los tres
ejecutables. Se necesitan los tres paquetes de la plataforma y una GPU NVIDIA.

La canónica se conserva como referencia al desarrollar las otras dos variantes.
La base actualmente incorporada es el sdist oficial `ecell4_base 2.1.2`; el
origen y su SHA-256 figuran en `upstream.lock.json`. Las actualizaciones desde
GitHub siguen `UPSTREAM.md`. No se necesita volver a clonar el código original
para editar estos fuentes, ni se afirma que la copia sea ya la última de GitHub.

## Reproducibility

The upstream `ecell4_base` 2.1.2 library enumerates molecular pools using
`std::unordered_map`. `SpatiocyteSimulator::initialize()` registers events in
that order, assigning random draws to different reactions on different C++
standard libraries. A fixed seed alone therefore does not reproduce the same
trajectory on Windows and Linux.

The issue also exists in upstream GitHub commit
[`455a912d711aaf2cbfd4e77b5e79c59e00086646`](https://github.com/ecell/ecell4_base/blob/455a912d711aaf2cbfd4e77b5e79c59e00086646/ecell4/spatiocyte/SpatiocyteSimulator.cpp#L19).
Our Python model exporter correctly sets the seed before molecule placement.

`build.py` builds the editable, versioned source in `src/ecell4_base/` and
downloads only the checksum-pinned `greens_functions` dependency. The maintained
source sorts species by their serial/name before registering Spatiocyte events. Reaction definitions, rates, and the RNG
algorithm are preserved. The patched extension exposes
`__lsym_reproducibility__ = "sorted-species-v1"` and its wheel version is
`2.1.2+lsym.8` (canonical), `2.1.2+lsym.8.threads` (threads) or
`2.1.2+lsym.8.cuda1` (hybrid CUDA).
The sorting fix originally shipped in the earlier `lsym.1`/`lsym.2` builds.

La revisión `lsym.4` corrige errores científicos de eventos, canales competidores,
consumo de partículas y ubicación/creación de productos. Optimiza primero la
canónica con máscaras compactas y un índice espacial de vecindad fuera de la red;
`std-thread-surface-v2` reutiliza esos kernels. Los casos corregidos pueden cambiar
respecto a `lsym.3`: consultar el [informe de auditoría](../../docs/spatiocyte-audit-v2.md).
Conservar los ejecutables anteriores para sus checkpoints exactos.

`lsym.6` corrige colocaciones parciales, soporte de partículas actualizadas,
registros de reacción, intervalos nulos, observadores ante eventos simultáneos
y asignación de productos. Véanse el [informe de consistencia](../../docs/spatiocyte-consistency.md)
y `tests/test_spatiocyte_consistency.py`. Las correcciones nacen en la canónica
y se comparten con hilos/CUDA; no trasladan la cinética a PBD.

`lsym.7` conserva máscaras superficiales mientras su elegibilidad no cambie,
cachea canales competidores con invalidación por revisión del modelo y añade
cálculo por lotes de vecinos 3D y umbrales de aceptación. Véanse las decisiones,
los controles, la comparación exacta con `lsym.6` y las mediciones en
[spatiocyte-compute.md](../../docs/spatiocyte-compute.md).

## Exact continuation

The maintained headers contain a narrowly scoped friend accessor and bindings
from `src/ecell4_base/ecell4/python_api/exact_checkpoint.hpp`. These changes are
versioned as source; builds do not inject or reapply patches. The additional marker is
`__lsym_checkpoint__ = "ecell4-native-exact-v1"`. The helper serializes primitive
JSON values; it never deserializes object pointers or executable pickle data.

For Gillespie it restores pending reaction/waiting time and species order,
rebuilding integer propensity caches. For Spatiocyte it restores the scheduler's
items, heap and IDs, species/particle pool ordering, diffusion parameters,
generated intermediates and molecular IDs. ODE has no persistent step-controller
cache: its settings and original integration boundaries are retained. The Python
helper restores RNG **after** native constructors, so temporary random draws
during reconstruction cannot alter continuation. Observer samples and the
`run(..., is_dirty)` phase are saved separately.

The deadline observer returns at existing safe steps without introducing new
`step(upto)` boundaries. At a progress-segment endpoint it lets `run()` finish its
normal terminal step, including Spatiocyte's fractional diffusion finalization.
The regression tests compare enabled/disabled checkpoints as well as resumed
runs; matching two checkpoint-enabled runs alone would miss this distinction.

The supported scope is the editor's static NetworkModel, fixed mass-action
reactions and fixed-interval number observer. Runtime fingerprints enforce the
same build/platform for exact recovery; cross-platform continuation is not
claimed. Run `projects/server/tests/verify_exact_http.py` against each packaged binary
to compare hard exits and recovery with uninterrupted trajectories.

Build with Python 3.11, CMake 3.x, Ninja, Boost headers, HDF5 including its C++
and HL components, GSL, and pybind11 2.11.1. On Windows also install delvewheel
1.12.0 and run from an x64 Visual Studio developer environment. Set
`ECELL_NATIVE_PREFIX` to the dependency prefix containing `include`, `lib`, and
`bin`; a conda environment's `Library` directory is one supported layout.
For example, the Windows dependencies can be prepared with conda-forge's GSL
2.7, HDF5 1.14.6, Boost headers 1.84, CMake 3.31, Ninja, and the netlib BLAS/CBLAS
variants. The Linux build uses Debian 12's compiler and development packages.

Both root build scripts compile and install this patched dependency before
packaging the engine. A native build directory contains `provenance.json`
with the complete patched source file hashes and the wheel checksum. Compare
`source_files_sha256` between platforms: platform-specific binaries and system
libraries naturally have different hashes.

The macOS build also uses this dependency, with native Intel and Apple Silicon
hosts, Python 3.11 and the pinned conda dependencies in `../server/macos-environment.yml`.
It sets the target architecture and minimum OS explicitly and uses delocate to
bundle native libraries before PyInstaller. Both native builds and packaged
functional checks passed in [GitHub Actions](https://github.com/rmtnez/ECELL4/actions/runs/48315590793).
Those macOS artifacts use the earlier canonical native release. This first
threads release is built and validated separately on Windows and Linux; it does
not replace the verified canonical macOS downloads. See `../../docs/macos.md`.

The resident scheduler now has a shared editor adapter in
`backends/resident/resident_web.py`. The reference wheel is still used for
initialization and exact native recovery. The optional Apple implementation
in `backends/metal/` uses the existing C++ thread pool and Metal compute
encoders. Its host-side transaction tests run on Windows and Linux. Building
and validating the Apple binaries remains pending. See
[the verification report](../../docs/resident-webmetal-20261213.md).

`GET /version` identifies the engine release and the native patch. The packaged
smoke test rejects the unpatched upstream library.

## Comparing trajectories

Export the project through `buildEcell4Json` into a request JSON with a fixed
seed. Copy `projects/server/tests/reproducibility_probe.py` to a file ending in `sim.py`.
Set `ECELL_REPRO_PAYLOAD` to the request path and `ECELL_REPRO_OUTPUT` to an
output path, then run each platform's packaged engine with that script path.
`ECELL_REPRO_DURATION=20` runs a short check while preserving the original
snapshot and count-observer intervals. Omit it for the complete project.

Compare the two JSON outputs with:

```text
python projects/server/tests/compare_reproducibility.py windows.json linux.json
```

The probe includes a two-reaction regression with reversed species insertion,
fixed-seed RNG samples, molecule counts, and spatial-state hashes with positions
rounded to 12 decimal places. It checks the actual native and packaged code;
successful HTTP responses alone do not establish numerical reproducibility.
This verifies the tested trajectories, not statistical equivalence of every
solver, architecture, version, or model.

## Standalone build and upstream maintenance

From the monorepository root:

```sh
python -B projects/engine/build.py --build-dir .build/native --jobs 2
```

In the exported engine source ZIP, run `python -B build.py --build-dir
.build/native`. The wheel is in `.build/native/wheels/`; this requires no server,
React, Node or FastAPI. On Windows supply `--prefix` and build from an x64
Visual Studio developer terminal. Dependencies and strict floating-point flags
are unchanged. The original project separation preserved 430 build inputs;
current provenance also records the explicit profiling and threads adapters.

The 2.1.2 baseline is intentionally preserved during this reorganization; it is
not a claim that 2.1.2 is the newest GitHub commit. `upstream.lock.json` identifies
the exact unmodified ancestor by URL and SHA-256. `upstream.py` stages a real
three-way merge and refuses to apply unresolved conflicts or overwrite edits
made after preparation. See `UPSTREAM.md` for the standalone workflow.

Build the CPU backend with `--backend threads`, and set the worker count with
`ECELL_SPATIOCYTE_THREADS=4` or `world.set_num_threads(4)`. It preserves serial
RNG, reaction and event ordering; the current parallel scope is surface-neighbor
preparation on built-in HCP spaces. The default count is 1. See
[`backends/threads/README.md`](backends/threads/README.md) for profiling,
statistical comparison, fallbacks and checkpoint compatibility. Build CUDA with
`--backend cuda`; see [`backends/cuda/README.md`](backends/cuda/README.md).
Neither backend depends on HTTP.
