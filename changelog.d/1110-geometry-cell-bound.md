### Fixed

- The test `towers-input-geometry-gpu` bounds the cell edges of a continued run by $32\cdot2^{-23}$ of the largest edge where two uninterrupted runs agree exactly. Its floor of $10^{-6}$ nm was below a few binary32 roundings of the edges after 100 continued NPT steps, and the test failed once in six runs. The test also checks that the floor stays below a hundredth of the change of the edges over those 100 steps (#1110).
