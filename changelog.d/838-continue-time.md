### Fixed

- **Bitwise-identical H5MD and checkpoint times across `--continue`** (#838). `Output::getTime` previously computed `firstTime + (step - firstStep) * timestep` from the continuation checkpoint, which differed by 1--2 ulp from the uninterrupted run's origin. Continued runs with an unchanged time step now compute step times from the beginning of the run (`first_step` and `first_time` stored in the checkpoint), matching uninterrupted H5MD and checkpoint `time` datasets byte for byte.
