# E-Cell4 macOS engines

The macOS build uses the maintained native engine and Metal backend under
`projects/engine` and the HTTP runtime and packaging tools under `projects/server`.
This snapshot combines the `20261214-cuda-diffusion` shared runtime with the
subsequent Metal volume diffusion and restart tests. Windows and Linux builds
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
periodic HCP models. Look for all three markers in the same verification log.

- `PASS metal`
- `PASS Metal volume and restart`
- `PASS Metal HCP`

A run without a Metal device can test CPU behavior only. The new fast path
covers reaction-free volume walks. Surface recruitment and exact checkpoint
continuation through the Metal HTTP interface remain unsupported.
The packaged binaries use ad hoc signing by default. This workflow does
not notarize or publish downloads to a website.
