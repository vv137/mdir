# D[independent-coupling-intervals]

Recorded at its merge.

**The interval of the barostat (`[barostat] interval`, $N_P$) and that of the removal of the motion of the center of mass (`[dynamics] center_of_mass_interval`, $N_C$) may differ from the interval of the thermostat (`[thermostat] interval`, $N_T$).** The schedule closes a period every $N_g = \gcd$ of the intervals that are not 0, and at the end of each closing step acts with the couplings whose interval divides the number of steps taken since the start of the run. With the three intervals equal, as every input without both keys given and different, the program is the one of before, bitwise. Issue #1075.

## 1. Why

The run input of the protein–DNA system of #1073 couples the thermostat every 50 steps, the barostat every 20, and removes the motion of the center of mass every 10 (`nsttcouple`, `nstpcouple`, `nstcomm`). MDIR required the three to be equal (D72, the "in M1" refusals of `resolveControlCoupling`), so a run of that system could not take the schedule of its input. 20 does not divide 50: a schedule of nested loops, in which each interval divides the next, cannot hold it.

## 2. The keys

No key is added. The existing ones keep their meaning and defaults:

| Key | Default | Was | Now |
|---|---|---|---|
| `[thermostat] interval` | `center_of_mass_interval` if given and not 0, else 10 | $N_T$ | $N_T$ |
| `[barostat] interval` | $N_T$ | had to equal $N_T$ | any positive $N_P$ |
| `[dynamics] center_of_mass_interval` | $N_T$ with a thermostat, else 0 | 0 or $N_T$ | 0 or any positive $N_C$ |

An input that gives at most one of them, or gives them equal, resolves as before and builds the same program.

## 3. The schedule

Let $N_g = \gcd(N_T, N_P, N_C)$ over the intervals that are not 0. The level `couple` of `Builder::setSchedule()` takes $N_g$ in place of the common interval: a period of $N_g$ steps is $N_g - 1$ plain steps and one closing step, or $N_g - 2$ and two under a Trotter barostat (D92). At the end of the closing step that completes step $n$ of the run (counted from its first step, as the rows of the log are), the couplings act whose interval divides $n$, in the order of before:

1. the removal of the motion of the center of mass, whose kinetic energy $K_\text{cm}$ goes to the bath;
2. the thermostat, on the kinetic energy that the removal of this step leaves: the optimal estimate $K_T$ of Section 6.5 less the $K_\text{cm}$ removed at this step, 0 if none was;
3. the barostat, from the pressure of the state at the end of the step, as before (its kinetic part without the motion of the center of mass whenever the run removes it, $N_C > 0$), applied to the velocities that the first two left.

When all three act at a step, these are the operations of before, written as one map over the velocities as before. When only some act, each acts in a loop of one trip or none (the form `frameIfDue` already takes), so that the program holds one site of each coupling at the closing step and one at the step of energies, not one per combination. The conserved energy counts what each one takes or gives, as before.

The program decides which couplings act from the step number at run time. $N_T$, $N_P$, $N_C$, the time constants, $c = e^{-N_T\Delta t/\tau_T}$, and $f = \beta_T N_P\Delta t/\tau_P$ keep their meaning: each coupling integrates over its own interval. The chain of Nosé and Hoover integrates over $N_T\Delta t$, as before.

### Multiples

- `steps`, `energy_interval`, `trajectory_interval`, and `checkpoint_interval` are multiples of $N_g$ (before: of the common interval, which was $N_g$).
- With intervals that differ, `checkpoint_interval` is also a multiple of $N_L = \mathrm{lcm}(N_T, N_P, N_C)$, so that a run continued from a checkpoint (D129, D131) takes the couplings on the steps of the run that did not stop.
- The rows of the log fall on closing steps, at which some couplings may not act; their conserved energy counts what acted.

## 4. Barostat work

`EXACT` and `FIRST_ORDER` act at the end of the closing step of a period and take any $N_P$ that is a multiple of $N_g$.

`TROTTER` and `TROTTER_FIRST_ORDER` close a period of the barostat with two steps: the step whose pressure gives the strain and the step that scales the cell within its drift (D92). This PR keeps that closing as it is (the physics of the Trotter closing steps is #1092). It requires the barostat to act at every closing, $N_P = N_g$, that is $N_P$ dividing $N_T$ and $N_C$:

- given `TROTTER` or `TROTTER_FIRST_ORDER` with $N_P \ne N_g$, the run is refused;
- `AUTO` (D469), where it would take `TROTTER` and $N_P \ne N_g$, takes `EXACT`, and the log and the manifest state why.

## 5. Refused

Each with a message that names the keys:

- Langevin dynamics with $N_P$ and $N_C$ different from `[thermostat] interval`, which under `LANGEVIN` only paces them (D135).
- A Python `Simulation` (the program of segments): `Ensemble` has one `coupling_period` for the thermostat and the barostat, and `com_period` must equal it, as before.
- `TROTTER` or `TROTTER_FIRST_ORDER` with $N_P \ne N_g$ (Section 4).
- `checkpoint_interval` not a multiple of $N_L$ with intervals that differ.

## 6. The step graph

`GRAPH` replays the loop of the ordinary steps of a period, of which there are $N_g - 1$, or $N_g - 2$ under a Trotter barostat. `Control::stepGraphRefusal()` counts them with $N_g$. The loops of one trip or none hold couplings and are not ordinary; `TowersStepGraph` does not capture a loop that holds a coupling at any depth. The setup trial of `AUTO` (Run.cpp, `StepGraphTrial`) sets every interval that is not 0 to $\min(N_g, 17)$, so that it times the same ordinary loop, and keeps the barostat's work that the run resolved (before, it left the barostat's interval as it was, and resolved `AUTO` from it). The trials of the search of the skins (`lib/Compiler/Skins.cpp`) run in parts, the program of segments, which takes every coupling at each closing step: they set every interval that is not 0 to $N_g$.

Under a barostat every closing step computes the virial (D470), also at the closings at which the barostat does not act, so that a period has one closing program.

## 7. GROMACS

MDIR reads no mdp file. Of a GROMACS input, `nsttcouple` corresponds to `[thermostat] interval`, `nstpcouple` to `[barostat] interval`, `nstcomm` to `center_of_mass_interval`, and `nstcalcenergy` to `energy_interval` (docs/driver.md). The step within an interval at which GROMACS couples is not reproduced.

## 8. Validation

**The default is the program of before.** `scripts/builder-equivalence/check.py compare` of the base of this branch against it, over the control files of the examples, the tests, and the Amber suite (284 files): the printed and raw modules for the CPU and the GPU, of the run and of the program of segments, and the lowered CPU programs. Every case is identical except the three control files that this change is about: the two decks of `coupling-errors.test` that now test Langevin dynamics, and the deck of `coupling-intervals.test`. Trajectories, 400 steps of the dipeptide in water (1,168 particles, PME, SHAKE and SETTLE), base against this branch: bitwise equal rows of the log and DCD files on the CPU in double precision (NVT, NVE with the removal, NPT under `TROTTER`, `EXACT`, and `FIRST_ORDER` with leapfrog), and on an RTX 4090 in the deterministic mode, `mixed` and `double` (NPT `TROTTER`, `EXACT`, `FIRST_ORDER` with leapfrog, NVT). Since the program is the same, its rate is that of `main`, and no timing was taken.

**The steps of the couplings** (`MDIR_COUPLING_TRACE`, `coupling-intervals.test`, `coupling-intervals-gpu.test`). Thermostat 50, barostat 20, removal 10, 200 steps: the removal at every multiple of 10 (20 times), the barostat at multiples of 20 (10), the thermostat at multiples of 50 (4), in the order removal, thermostat, barostat at a step where several act. The same steps with energies every 10 and every 100 steps, whose closing steps run in the loop of the periods; there the trajectory is the same to the bit (CPU, double, velocity Verlet with `EXACT`, leapfrog with `FIRST_ORDER`, `TROTTER` with the barostat every 10). On the GPU, the same steps under `LAUNCH` and `GRAPH`, with energies every 10 and 50, 20 replayed chunks of 9 ordinary steps; in the deterministic mode the coupling step on the device and on the host give the same rows to the bit, with energies every 10 and every 100. A run of 200 steps and one of 100 steps continued with `--continue` give the same row at step 200 (checkpoint every 100 = $N_L$).

**The conserved energy, without statistics.** On the argon–krypton mixture of `barostat.test` (CPU, double, `EXACT`, 2000 steps, energies every 10), the change of the conserved energy over the intervals that follow a scaling, a thermostat, or a removal alone: $+4.7\times10^{-5}$, $-1.5\times10^{-4}$, and $+3.8\times10^{-5}$ kcal/mol on average (99, 39, 80 intervals), against a root mean square of $7$–$9\times10^{-4}$ kcal/mol, the rounding of the printed values: no coupling adds a bias. The relative change over the run, five seeds each: $(1.12\pm0.07)\times10^{-5}$ for 50/20/10, $(9.2\pm1.3)\times10^{-6}$ for 50/10/10, $(1.03\pm0.03)\times10^{-5}$ for 10/10/10.

**Statistics.** JAC NPT (23,558 atoms, 2 fs, constraints, `EXACT`, $\tau_T$ 1 ps, $\tau_P$ 2 ps, mixed precision, RTX 4090), 1 ns a run, the first 100 ps left out, the mean over seeds and its standard error over seeds. The conserved-energy slope is a linear fit per run. There is no independent oracle for C-rescale at intervals that differ: OpenMM's Monte Carlo barostat is another barostat. The check is therefore that the ensemble does not depend on the schedule.

| $N_T/N_P/N_C$ | Seeds | $\langle T\rangle$ (K) | $\langle V\rangle$ (Å³) | $\langle P\rangle$ (atm) | $dH'/dt$ (kcal/mol/ns) |
|---|---:|---:|---:|---:|---:|
| 50/50/50 | 3 | 299.92 ± 0.05 | 234,382 ± 47 | −2.3 ± 3.2 | −2.1 ± 0.3 |
| 20/20/20 | 6 | 299.93 ± 0.03 | 234,341 ± 32 | 0.8 ± 2.4 | −1.0 ± 2.9 |
| 10/10/10 | 6 | 299.96 ± 0.04 | 234,356 ± 39 | 0.3 ± 3.3 | −1.2 ± 3.3 |
| 50/20/10 | 6 | 299.96 ± 0.03 | 234,343 ± 31 | 0.0 ± 2.1 | 8.1 ± 2.3 |
| 50/10/10 | 6 | 299.95 ± 0.03 | 234,350 ± 30 | −0.1 ± 3.0 | 1.5 ± 2.4 |
| 50/20/20 | 3 | 299.92 ± 0.06 | 234,390 ± 21 | 2.2 ± 3.7 | 3.8 ± 3.8 |
| 40/20/20 | 3 | 299.92 ± 0.03 | 234,392 ± 60 | 1.0 ± 4.2 | 5.6 ± 1.5 |
| 50/10/10, `TROTTER` | 3 | 299.93 ± 0.04 | 234,332 ± 51 | 1.5 ± 6.2 | 9.3 ± 2.0 |
| 10/10/10, `TROTTER` | 3 | 299.90 ± 0.07 | 234,372 ± 60 | 1.8 ± 6.7 | 9.1 ± 1.1 |

$\langle T\rangle$, $\langle V\rangle$, and $\langle P\rangle$ agree within their errors across every schedule. The slope of the conserved energy under `EXACT` is between −2 and +2 kcal/mol/ns with equal intervals. Where the thermostat's interval differs from the barostat's, it is +4 to +8 (50/20/10: 8.1 ± 2.3, 2.3 standard errors from 10/10/10). This is $1.4\times10^{-4}$ of the conserved energy per ns, the size of the drift of the Trotter count. It does not depend on whether the barostat acts in a loop of one trip (50/20/20) or at every closing (40/20/20). In double precision (the same system, 300 ps a run, the first 50 ps left out, three seeds) 50/20/10 gives $10.3\pm2.5$ and 10/10/10 $9.3\pm6.1$ kcal/mol/ns, $\langle T\rangle$ $299.91\pm0.05$ and $299.83\pm0.08$ K, $\langle V\rangle$ $234{,}343\pm100$ and $234{,}249\pm56$ Å³: no difference. With the checks on the mixture, which find no bias per coupling, the difference in mixed precision is either a fluctuation (the slopes of single runs spread by ±6 kcal/mol/ns) or an effect of the rounding of mixed precision that depends on the schedule; it is not established which (§9).

## 9. Open

- The slope of the conserved energy in mixed precision where $N_T \ne N_P$ (§8).
- The questions of the draft PR: the phase of the couplings, the multiples of the outputs, the Trotter closing steps with $N_P \ne N_g$, the pressure at closings without the removal, Python, and Langevin dynamics.
