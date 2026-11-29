# The standing throughput benchmark

`throughput.py` measures the whole-step rate of MDIR on a fixed set of
systems, in one job that has a GPU to itself. It is the record of
throughput that the docs and the paper cite, and the way to time a change
against `main`: give it both builds, and it interleaves them. The
correctness suite (`check-mdir`) times nothing and never runs it
([building.md, Section 6](../../../docs/building.md#6-testing)).

## Systems and configurations

| Name | Atoms | Input | Cutoff and modifiers | Thermostat and barostat |
|---|---:|---|---|---|
| `jac` | 23,558 | Amber suite: NVT from `JAC_production_NVE`, NPT from `JAC_production_NPT` | 8 Å | $\tau_T$ 1 ps, $\tau_p$ 2 ps |
| `factorix` | 90,906 | Amber suite `FactorIX_production_NVE` / `_NPT` | 8 Å | 1 ps, 2 ps |
| `cellulose` | 408,609 | Amber suite `Cellulose_production_NVE` / `_NPT` | 8 Å | 1 ps, 2 ps |
| `stmv` | 1,067,095 | Amber suite `STMV_production_NPT_4fs` for both, at 2 fs with its repartitioned masses (the suite has no other STMV) | 8 Å | 1 ps, 2 ps |
| `tip3p_10k` | 9,989 | 3,222 TIP3P waters and KCl in a cubic box of 46.7 Å | 9 Å | 1 ps, 2 ps |
| `trpcage_ff19sb_opc` | 8,602 | Trp-cage TC5b, ff19SB and OPC, rhombic dodecahedron | 12 Å, potential shifts of LJ and Coulomb, dispersion correction; PME tolerance $10^{-6}$ | 0.5 ps, 1 ps |
| `trpcage_ff14sb_tip3p` | 6,545 | Trp-cage TC5b, ff14SB and TIP3P, rhombic dodecahedron | 12 Å, LJ switch 10–12 Å (`SQUARED_DISTANCE_SWITCH`), Coulomb shift, no dispersion correction; PME tolerance $10^{-6}$ | 0.5 ps, 1 ps |

Every run is at 2 fs, in mixed precision, with velocity Verlet, the bonds
of hydrogen constrained and rigid water, V-rescale in NVT and V-rescale
with isotropic C-rescale at 1 atm in NPT. The thermostat acts every 10
steps in NVT and both act every 25 in NPT, except on Trp-cage, where both
act every 10. Everything else is left to MDIR: the neighbor structure, the
reaches of the lists, the PME tolerance, grid and kernel (except on
Trp-cage), the step graph, and the streams.

Two configurations: `AUTO`, the control files above as they are, and
`TOWERS`, with `neighbor_structure = "TOWERS"`, which runs only where
`mdir check` accepts it on that input; a refused input gets a row with
the reason and no rate. Where AUTO already takes TOWERS, the two rows
differ by the launch trial of an explicit TOWERS.

## Protocol

- **Arms.** An arm is a build and a configuration. Each arm has its own
  compile cache and cache of skins in the work directory, so no arm
  reuses another's trials.
- **Warm run.** Each system and ensemble first runs every arm once,
  untimed (4 rows), to compile and to take the trials.
- **Passes.** Then `--repeats` passes (3 by default); a pass runs every
  arm once, and every second pass runs the arms in the reverse order.
  With two builds, they interleave within each pass.
- **Rate.** A run writes 100 rows; `MDIR_CHECKPOINT_TIMES=1` prints the
  time between two rows as the device finishes them. The rate is the
  10%-trimmed mean of the intervals of the second half of the run.
  `stationary` is true when the trimmed means of the third and the fourth
  quarter agree within 2%.
- **Clocks.** nvidia-smi samples the SM clock, the temperature and the
  power every 500 ms during each run; `device.txt` records the device,
  its driver and its clocks at the start and the end of the job.
- **Lengths.** JAC, TIP3P 10k and Trp-cage 100,000 steps, Factor IX
  50,000, Cellulose 10,000, STMV 5,000: about 10 to 20 s a run on an
  RTX 4090. `--steps-scale` shortens every run, for a trial of the job.

## Output

In the work directory:

- `runs.jsonl`: every run, warm ones included, with its rate, clocks,
  and conditions;
- `throughput.csv` and `throughput.json`: one row an arm, with the mean,
  lowest, and highest rate of its passes in ns/day, µs per step, and the
  conditions of the row. The conditions come from the run's manifest:
  the build's commit, the device model, the neighbor structure and its
  reach, the PME kernel, grid, order, and $\beta$, and the step graph and
  term streams; `pme_tolerance` is $\mathrm{erfc}(\beta r_c)$ of that
  $\beta$. The cutoff, the constraints, and the coupling intervals are
  those of the control file.

## Inputs

The Amber systems come from the prepared suite in `MDIR_BENCH_DIR`
([amber/README.md](../amber/README.md), `bench.py prepare`). The other
three come from `MDIR_THROUGHPUT_INPUTS`, a directory with
`tip3p_10k/`, `trpcage_ff19sb_opc/`, and `trpcage_ff14sb_tip3p/`, each
holding `system.prmtop` and `start.rst7` in the Amber format. They are not
in the repository; the Trp-cage systems were built with tleap from the
original GROMACS inputs of the TOWERS work.

## Use

```sh
export MDIR_BENCH_DIR=<prepared Amber suite> MDIR_THROUGHPUT_INPUTS=<dir>
# main against a change, in one job that has the GPU to itself:
scripts/benchmarks/throughput/job.sh WORK main=<main tree>/bin/mdir \
    change=<tree>/bin/mdir
# a short trial of some systems:
scripts/benchmarks/throughput/job.sh WORK main=<tree>/bin/mdir -- \
    --systems jac tip3p_10k --steps-scale 0.1
```

`job.sh` takes the work directory, the builds as `LABEL=PATH`, and after
`--` any option of `throughput.py`. Run it where nothing else computes on
the device; on a cluster, as an exclusive job of one GPU that refuses to
start beside another process. A comparison of builds compares rows of
the same device model only.
