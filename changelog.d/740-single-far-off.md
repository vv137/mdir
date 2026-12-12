### Fixed

- **GPU neighbor matrix far-off coordinate threshold in single precision** (#740). The f32 specialization of the GPU neighbor-matrix build previously narrowed the double-precision `1.0e100` bound to `+inf` (`0x7F800000`), leaving the far-off check false for infinite coordinates in single precision. The f32 build now uses a finite `1.0e30` bound while f64 keeps `1.0e100`.
