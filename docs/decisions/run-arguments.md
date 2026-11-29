# D[run-arguments]

Recorded at its merge.

**The entry takes the outermost dynamics loop count and the random seed as 64-bit integers.** Step G of #810. Previously changing only the length or seed of a stochastic run could trigger host code generation again, measured at 6.8 s on a small system and 12 s on a system of about 23,000 atoms. Langevin and Brownian dynamics also embedded the seed in their particle kernels.

Validation requires `steps` to be a multiple of each enabled interval and the intervals to nest. The driver records the trip count of the outermost existing level in `Program::runCount`. The levels are checkpoint segments, frames, energy evaluations, coupling periods, and plain steps, from outermost to innermost where present. It passes the count at invocation. Inner counts, the placement of outputs, and the closing steps of a coupling period stay specialized. The outer loop executes zero or one iteration when given those counts. The initial evaluation and finish remain outside the loop.

The entry receives the seed after the starting step and run count. V-rescale and both C-rescale paths pass it to their coupling calls. The noisy step programs take it as a scalar operand. Their Philox particle maps capture it alongside the absolute step, and GPU outlining passes it as a kernel operand. Each key word is still a 32-bit word, extracted from the same half of the seed and advanced modulo $2^{32}$ in the original round order. The conversion to uniform variates, the Box–Muller transform, the integrator, and the order of operations are unchanged. Initial velocity draws, checkpoints, and compatibility fingerprints still use the seed on the host.

Programs of segments already take counts through the part boundary. They share the entry ABI and use the seed of the simulation's control for each activation. A frame evaluator gets its work from the host and performs no stochastic coupling. Minimization retains its own schedule and ignores the added arguments. A continuation passes its restored step at run time, even if that step is off a period boundary. The schedule counts from that step. The restart path still depends on whether the entry takes forces and whether pressure state is available.

The host object and GPU cache keys still describe the code being compiled. With the same compiled schedule and other code-generation choices, changing only the run length or seed now gives the same module. Intervals that change the loop nest or its periods remain structural. When frames are more frequent than energy rows, thinning those rows is still done by the host.

The CLI tests cover V-rescale and C-rescale on CPU and GPU, and Langevin on GPU. They check cache statistics, the rows taken at different run lengths, and deterministic seed replay from given velocities. The Python test checks identical program text, reuse of the disk object across independently compiled programs, and the effect of the seed on the state.
