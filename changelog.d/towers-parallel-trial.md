### Changed

- Deduplicate and parallelize TOWERS setup-trial compilation: compile the shared rebuild/input kernels once per pack mode, fingerprint the lowered pair IR to check the grid cache before compiling force kernels, and lower/serialize all candidate force and stripe-retry GPU modules in parallel across `MDIR_COMPILE_THREADS`. Cuts cold TOWERS setup trial time by 8.0×–8.7× (e.g., 122 s to 14 s on the 34,779-atom hexagonal cell and 79–83 s to 9–10 s on JAC and Factor IX with `MDIR_COMPILE_THREADS=8`) and warm-PTX shape-miss trial time by 6.0×–7.1× without dropping any candidates (D471).
