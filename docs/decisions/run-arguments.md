# D[run-arguments]

Recorded at its merge.

**The entry takes the outermost dynamics loop count and the random seed as 64-bit integers.** Step G of #810. Previously changing only the length or seed of a stochastic run could trigger host code generation again, measured at 6.8 s on a small system and 12 s on a system of about 23,000 atoms. Langevin and Brownian dynamics also embedded the seed in their particle kernels.

Validation requires `steps` to be a multiple of each enabled interval and the intervals to nest. The driver records the trip count of the outermost existing level in `Program::runCount`. The levels are checkpoint segments, frames, energy evaluations, coupling periods, and plain steps, from outermost to innermost where present. It passes the count at invocation. Inner counts, the placement of outputs, and the closing steps of a coupling period stay specialized. The outer loop executes zero or one iteration when given those counts. The initial evaluation and finish remain outside the loop.

The entry receives the seed after the starting step and run count. V-rescale and both C-rescale paths pass it to their coupling calls. The noisy step programs take it as a scalar operand. Their Philox particle maps capture it alongside the absolute step, and GPU outlining passes it as a kernel operand. Each key word is still a 32-bit word, extracted from the same half of the seed and advanced modulo $2^{32}$ in the original round order. The conversion to uniform variates, the Box–Muller transform, the integrator, and the order of operations are unchanged. Initial velocity draws, checkpoints, and compatibility fingerprints still use the seed on the host.

`dyn.velocity_rescaling`, `dyn.cell_rescaling`, and `dyn.noise` take the runtime seed as an `i64` SSA operand.

Programs of segments already take counts through the part boundary. They share the entry ABI and use the seed of the simulation's control for each activation. A frame evaluator gets its work from the host and performs no stochastic coupling. Minimization retains its own schedule and ignores the added arguments. A continuation passes its restored step at run time, even if that step is off a period boundary. The schedule counts from that step. The restart path still depends on whether the entry takes forces and whether pressure state is available.

The host object and GPU cache keys still describe the code being compiled. With the same compiled schedule and other code-generation choices, changing only the run length or seed now gives the same module. Intervals that change the loop nest or its periods remain structural. When frames are more frequent than energy rows, thinning those rows is still done by the host.

## Validation

GPU measurements used an RTX 4090.

- `mdir emit --stage=lowered` on the dipeptide with PME, on CPU and GPU, covered V-rescale NVT, C-rescale NPT, Langevin, and NVE. On main, changing `seed` changed the module text for every stochastic run, and changing `steps` changed it for every run. On the branch, either change left the text identical. Changing `energy_interval` still changed it.
- With names removed, the GPU binary multisets matched main for MATRIX, GROUPS, and TOWERS in NVT and NPT, in mixed and double precision (TOWERS in mixed only). With Langevin, two modules differed from main. Those noise kernels now take the seed as an operand.
- With the same control file and `deterministic = true`, MATRIX matched main bit for bit on CPU and GPU in mixed and double precision. The comparisons covered energies, every H5MD trajectory dataset, and checkpoints (`mdir checkpoint`) for V-rescale NVT and C-rescale NPT with trajectory and checkpoint output or with energies only, Langevin, and restarts on a period (step 16) and off a period (step 5 of NVE, continued with a coupling period of 2). GROUPS and TOWERS reject deterministic mode. In mixed precision, the largest relative difference in an energy column ranged from $1.5 \times 10^{-6}$ to $7.1 \times 10^{-6}$ between main and the branch, and from $2.6 \times 10^{-6}$ to $1.2 \times 10^{-5}$ between two runs of main. GROUPS energies in double precision were equal between main and the branch.
- In two jobs, a second `mdir run` using the same cache changed only `seed` or only `steps`. For the dipeptide (PME, NPT, V-rescale and C-rescale, 411 GPU modules), `compile_seconds` was 7.0–7.2 s on main and 4.0–4.3 s on the branch. For JAC (23,558 atoms, NPT, 627 GPU modules), it was 13.9–14.9 s on main and 7.4–7.9 s on the branch. The branch logged `host objects 0 compiled, 1 read` and read every GPU module. Main compiled the host object again.
- In Python, `Simulation(program)` for a new `mdir.compile` with another seed took 10.4–10.9 s on main and 5.4–5.8 s on the branch for the dipeptide, and 23.6–25.2 s on main and 11.4–12.0 s on the branch for JAC. The branch read the dipeptide host object from the cache, with engine time of 0.7–0.9 s compared with 5.7–6.1 s on main. The pipeline still took 4.7–4.8 s for the dipeptide and 9.9–10.7 s for JAC. Python already passed `steps` at run time.
- For JAC NPT at 50,000 steps, three runs per version in each of two jobs, with main and branch runs interleaved, took 0.124–0.131 ms per step on main and 0.123–0.128 ms per step on the branch.

## Not covered

Temperature and pressure stay compiled. Making them arguments would take `f64` entry values for the thermostat target kinetic energy and the barostat thermal energy and target pressure, as with the start values in D227. For Langevin and Brownian dynamics, it would also pass the spread of the noise as an operand of the step program and its kernels, as with the seed. The `mdir run` skin search (`MDIR_SKIN_SEARCH=auto`) depends on the number of particles times `steps`, so changing `steps` across the search threshold can still change the module.
