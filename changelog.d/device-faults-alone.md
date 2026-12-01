### Fixed

- The test suite no longer fails `barostat-rigid-gpu`, `barostat-ff19sb-gpu`, or `compile-cache-search-gpu` now and then with `CUDA_ERROR_LAUNCH_FAILED`. A test whose kernel fails on purpose (`DEVICE-FAULTS:`) now has the device to itself: on an RTX 4090, a failing kernel in one process ended the context of another process on the device (Xid 109). `docs/debugging.md` says how to recognize such a failure (D[device-faults-alone], #1086, #1028).
