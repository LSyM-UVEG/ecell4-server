# Reproducible Spatiocyte builds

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
`2.1.2+lsym.2`. Existing seeded trajectories can change after the sorting fix.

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
Final clean-machine verification for the current release is blocked by GitHub
account billing. See `../../docs/macos.md` for status and retry instructions.
The Windows/Linux native code is unchanged.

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
are unchanged. The source matches the previous 430-file build input exactly.

The 2.1.2 baseline is intentionally preserved during this reorganization; it is
not a claim that 2.1.2 is the newest GitHub commit. `upstream.lock.json` identifies
the exact unmodified ancestor by URL and SHA-256. `upstream.py` stages a real
three-way merge and refuses to apply unresolved conflicts or overwrite edits
made after preparation. See `UPSTREAM.md` for the standalone workflow.

Future implementations live in `backends/threads` (standard C++ threads, no MPI
or OpenMP) and `backends/cuda` (NVIDIA initially). Neither is implemented or
advertised as available. Keep solver code and tests independent of HTTP.
