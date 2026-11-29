# D[auto-step-graph]

Recorded at its merge.

**Where GRAPH is not eligible, `step_graph = "AUTO"` resolves to the value of the key not given, `"SPANS"` (`"LAUNCH"` on the CPU target), with category `rule`, the refusal of GRAPH in `graph_refusal`, and both in `reason`.** Issue #1082, after D439 (the AUTO trial) and D448 (spans).

## 1. The cause

`initialStepGraphChoice` (`tools/mdir/TowersShape.cpp`) set `LAUNCH` whenever `Control::stepGraphRefusal` was not empty, and the setup trial of `mdir run` did the same when its lowering found the program outside GRAPH's scope. D439 wrote AUTO when LAUNCH and GRAPH were the only values; D448 then made SPANS the default without changing the fallback. So on the groups and the matrix, where GRAPH is refused (`GRAPH requires TOWERS`), AUTO turned spans off. On a 34,779-atom protein–DNA system in a hexagonal cell (groups, NPT, mixed, RTX 4090, 2 fs, 0.239 ms a step with the default) this cost +11.5 and +8.5 µs a step in two jobs, against +8.5 and +8.5 µs for `LAUNCH` given.

## 2. The rule

1. [derived] SPANS gives results bitwise those of LAUNCH (D448, Section 2), so the choice changes the speed, not the trajectory. AUTO picks between LAUNCH and GRAPH by a trial only where GRAPH can run. Where it cannot, nothing is left to measure, and the request means the default.
2. The value is `SPANS` where `Control::spansRefusal` is empty (the GPU target), else `LAUNCH` (`SPANS requires the GPU target`). This holds in the deterministic mode too, where SPANS is bitwise LAUNCH (D448, Section 4).
3. The record (`resolved_choices.step_graph`, the `MDIR: step_graph` line, `run.step_graph` of `mdir check --json`):
   - `requested` `AUTO`, the `value`, category `rule`;
   - `graph_refusal`, the reason GRAPH is refused;
   - `reason`, e.g. `GRAPH requires TOWERS; AUTO keeps the default, SPANS`;
   - `spans` and `spans_reason` as before.
   The schema (`docs/run-manifest.schema.json`) adds `graph_refusal` and a branch of `oneOf` for this case. A refusal found by the setup trial (`too few warmed ordinary chunks to measure replay`, the lowering's `step_graph:` diagnostics) resolves the same way, with category `setup trial`.
4. Unchanged: the trial on eligible programs, the rule of 408,609 particles, and the value `LAUNCH` after a trial within the noise. Python refuses SPANS and keeps LAUNCH.
5. Overridable as before: `step_graph = "LAUNCH"` or `"SPANS"`, or `MDRT_SPANS=0`; `mdir pin` prints the resolved value.

## 3. Validation

- `test/Driver/step-graph-auto-groups-gpu.test`: the groups with AUTO resolve to SPANS, category `rule`, `graph_refusal` `GRAPH requires TOWERS`; the record passes the schema; the log ends with the counts of the spans; `mdir pin` prints `step_graph = "SPANS"`.
- `check_step_graph_scope.py`: every refusal of GRAPH (the matrix, the groups, the deterministic mode, PROLATE, a cutoff, leapfrog, Nose-Hoover, no ordinary steps) gives SPANS under AUTO, with the refusal in the record.
- `step-graph.test`: the CPU target gives LAUNCH, with both refusals in the reason.
