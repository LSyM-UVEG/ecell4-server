# E-Cell4 macOS engines

This repository builds and tests the Apple Silicon and Intel macOS executables.
Windows and Linux are built locally.

The maintained native source is in `projects/engine`; the HTTP server and packaging
are in `projects/server`. Run `bash build_macos_exe.sh` on macOS 15 or newer,
with `projects/server/macos-environment.yml` activated. GitHub Actions also checks
the packaged executables on a second Mac without the build environment.

Runtime release: `20261210-workspace-storage`.
