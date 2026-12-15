# E-Cell4 macOS engines

The macOS build uses the maintained native engine and Metal backend under
`projects/engine` and the HTTP runtime and packaging tools under `projects/server`.
This snapshot uses the `20261215-gpu-chains` shared runtime and ordered
volume diffusion in Metal and CUDA. Windows and Linux builds
are maintained separately.

## Build and verification

On a native Apple Silicon or Intel Mac with macOS 15 or later, activate the
Python 3.11 environment described by `projects/server/macos-environment.yml`.
Then run either or both commands from the repository root.

```bash
bash build_macos_exe.sh --backend canonical
bash build_macos_exe.sh --backend threads
```

Both variants include the resident CPU, threaded and Metal executors. The
[macOS Engines workflow](https://github.com/LSyM-UVEG/ecell4-server/actions/workflows/macos-engines.yml) builds
both architectures and exercises the packaged binaries again on clean macOS
15 and 26 runners. See the run for each commit for its current status.

On a Mac with a Metal device the checks compare the resident CPU and GPU
results for the HTTP reaction fixture, event scheduling, restart and
periodic HCP models. Look for all five markers in the same verification log.

- `PASS metal`
- `PASS Metal volume and restart`
- `PASS Metal HCP`
- `PASS Metal MinDE full`
- `PASS Metal MinDE recruitment`

A run without a Metal device can test CPU behavior only. On arm64, independent clocks allow grouping
rule-free 3D walks. For Intel diffusion (128 to 32,768 slots) and for
reactive models on either architecture (up to 32,768 slots), Metal prepares
up to 64 rows of Philox proposals
per submission and C++ resolves live contacts in logical order. Set
`LSYM_METAL_DIRECT=1` for direct per-step dispatch instead. Exact checkpoint continuation through the Metal
HTTP interface remains unsupported. The CI timing test compares the packaged
Metal library to bf0336a for 3D, 76ef2bd for membrane reactions, and the
direct resolver on the same runner. The benchmark checks the ordered CPU
state including identities, clocks and occupancy after every timed run.
The packaged binaries use ad hoc signing by default. This workflow does
not notarize or publish downloads to a website.
