### Fixed

- The TOWERS setup loads `libmdrt.so` before the CUDA runtime `libmdrt_cuda.so`, as the run does, so a driver copied out of a build tree that was later removed runs TOWERS. Before, the CUDA runtime looked for `libmdrt.so` in the removed tree, could not be loaded, and the setup refused with "a visible CUDA device is required to resolve launch resources" while a device was visible (#1157).
- When the TOWERS setup has no device to ask, its refusal names the reason: the library that could not be loaded and the loader's message, the device ordinal and its CUDA error, or that no device is visible. `mdir check` reports it in `run.neighbors.towers_shape.device_unavailable` and warns (`towers_cuda_runtime`) when the CUDA runtime cannot be loaded (#1157).
