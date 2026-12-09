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

`GRAPH` replays the loop of the ordinary steps of a period, of which there are $N_g - 1$, or $N_g - 2$ under a Trotter barostat. `Control::stepGraphRefusal()` counts them with $N_g$. The loops of one trip or none hold couplings and are not ordinary; `TowersStepGraph` does not capture a loop that holds a coupling at any depth. The setup trial of `AUTO` (Run.cpp, `StepGraphTrial`) sets every interval that is not 0 to $\min(N_g, 17)$, so that it times the same ordinary loop.

Under a barostat every closing step computes the virial (D470), also at the closings at which the barostat does not act, so that a period has one closing program.

## 7. GROMACS

MDIR reads no mdp file. Of a GROMACS input, `nsttcouple` corresponds to `[thermostat] interval`, `nstpcouple` to `[barostat] interval`, `nstcomm` to `center_of_mass_interval`, and `nstcalcenergy` to `energy_interval` (docs/driver.md). The step within an interval at which GROMACS couples is not reproduced.

## 8. Validation

To be filled in with the PR: the steps of each coupling from a trace; the default schedule bitwise against `main` (CPU and GPU, `mixed` and `double`); $\langle T\rangle$, $\langle V\rangle$, and the drift of the conserved energy for $N_T = 50$, $N_P = 10$ and $20$, $N_C = 10$ against all three equal; `GRAPH` and `AUTO` with the new schedules, and a negative test for every refusal.
