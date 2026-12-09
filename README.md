# E-Cell4 engine builds

Dedicated CI snapshot for rmtnez/ECELL4. The primary project remains in SVN.
Only engine source, native build dependencies and automated checks are stored here.

## macOS

Run **Actions > macOS Engines > Run workflow** on `main`.
The workflow builds native Apple Silicon (arm64) and Intel (x86_64) executables
on macOS 15, runs simulation and checkpoint checks, and then runs each package
on a second machine without the conda build environment.

Download the final **macos-arm64** and **macos-x86_64** artifacts only after both
build and clean-machine jobs succeed. Names ending in `-build` are intermediate.
Each final tarball contains the executable, hashes and verification reports.
Packages target macOS 15+, use ad-hoc signing and are not notarized.

The native E-Cell4 dependency is built from pinned upstream sources with the
same local patches as the Windows and Linux releases. See `backend/native/README.md`.
