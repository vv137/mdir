# D[continue-converged-minimization]

Recorded 2026-12-02.

## 1. Decision

Record early minimization completion in format-1 checkpoints via an optional `/parameters/mdir/minimization_stop` text attribute (`"converged"` when stopped by `force_tolerance` per D219, `"stalled"` when stopped below the step floor per D274, omitted when a minimization ran to its configured `steps` or for dynamics) and teach `mdir run --continue` to treat such checkpoints as complete with exit status 0, including when minimization converged at step 0 (#1034).

Changes:

- `include/mdir/Driver/Checkpoint.h`, `lib/Driver/Checkpoint.cpp`: add optional `Checkpoint::minimizationStop`, stored as `/parameters/mdir/minimization_stop` and included in `state_sha256` only when non-empty (leaving all existing format-1 checkpoints hash-compatible).
- `lib/Driver/Output.cpp`: populate `checkpoint.minimizationStop` in `writeState()` from `output.stalledStep` (`"stalled"`) and `output.convergedStep` (`"converged"`).
- `tools/mdir/Checkpoint.cpp`: display `minimization: <reason>` in `mdir checkpoint` when `minimization_stop` is present.
- `tools/mdir/Run.cpp`: in `mdir run --continue` for a minimization checkpoint,
  - refuse a checkpoint written by a non-minimization integrator;
  - report the run complete and exit 0 when `minimization_stop` is `"converged"` or `"stalled"` (even when `step < first_step + steps`, including `step == 0`);
  - if `step < first_step + steps` without `minimization_stop` (such as an older checkpoint or an increased `steps`), refuse with a message naming minimization rather than citing `checkpoint_interval`.
- Docs: update `docs/driver.md` (Sections 2.6 and 2.7) and `docs/paper/A-control-file.md` (Section A.6).
- Tests: add `test/Driver/continue-minimization.test`.

## 2. User-visible design

- No new control-file keys.
- Checkpoint format remains format 1 (D173): `/parameters/mdir/minimization_stop` is written only when a minimization stops early (`"converged"` or `"stalled"`) and is covered by `state_sha256`. Existing checkpoints without it continue to verify and read unchanged.
- `mdir checkpoint <file>` prints `minimization: converged` or `minimization: stalled` when present.
- `mdir run --continue` on a minimization whose output checkpoint records `minimization_stop` prints `MDIR: the run is complete: ...` and exits 0 without re-running (including step-0 convergence).
- `mdir run --continue` on a minimization whose output checkpoint holds fewer than `steps` steps and lacks `minimization_stop` exits 1 with a refusal explaining that a minimization writes its checkpoint only at the end and cannot be resumed with `--continue` (never citing `checkpoint_interval`).

## 3. Validation

- CPU (`mixed` and `double`) and RTX 4090 GPU (`mixed` and `double`):
  - `examples/ala3/1-min.toml` reproducer (`force_tolerance = 10.0`, `energy_interval = 100`): first `mdir run --continue` converges early and writes `minimization_stop = "converged"`; second `mdir run --continue` prints `MDIR: the run is complete` and exits 0.
  - `test/Driver/continue-minimization.test` verifies early convergence, step-0 convergence, D274 stall, full-step completion, refusal on an incomplete/extended minimization without citing `checkpoint_interval`, and a downstream dynamics run reading `[input] checkpoint` from a converged minimization checkpoint.
