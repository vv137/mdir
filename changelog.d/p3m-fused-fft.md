### Performance

- **Influence `"P3M"` takes the generated five-pass transform on a device** where the Gaussian influence does (`MDIR_PME_AXIS_FFT=on`, or AUTO on its measured range), in place of cuFFT; its virial is summed in the X pass from the alias rows of the tables. (D[p3m-fused-fft], #1173).
