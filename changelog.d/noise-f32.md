### Changed

- **The noise of Langevin and Brownian dynamics is drawn in binary32 in mixed and single precision** (D[noise-f32]). The Philox words are the same. Each becomes the binary64 uniform rounded toward zero to binary32, computed exactly, and the Box–Muller transform uses the accurate binary32 functions. The smallest uniform, and so the largest deviate (6.76), are those of binary64, and no deviate is 0. Double precision is unchanged, bit for bit. Mixed-precision trajectories differ from earlier ones by the rounding of the deviates.
