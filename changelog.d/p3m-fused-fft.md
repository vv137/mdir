### Performance

- **Influence `"P3M"` takes the generated five-pass transform on a device** where the Gaussian influence does (`MDIR_PME_AXIS_FFT=on`, or AUTO on its measured range), in place of cuFFT; its virial is summed in the X pass from the alias rows of the tables. On one RTX 4090 in mixed precision a step with P3M takes 2.2 % less time on TYK2 (70³), 5.4 % less at 7 Å on 96³, and 4.7 % less on JAC; on TYK2 it then takes the time of SPME (D[p3m-fused-fft], #1173).
