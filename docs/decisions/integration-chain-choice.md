# D[integration-chain-choice]

Recorded 2026-12-16.

**`[execution] integration_chain = "AUTO" | "ON" | "OFF"` records the chain of integration runs of D482 as an automatic choice and lets it be pinned. `AUTO`, the default, is a rule: on, on a device. The CPU target has no chain.** Issue #1153, after D482 (#1151), under the contract of automatic choices (#952).

## 1. Before

D482 lowers consecutive integration runs of a step as the stages of one chain on a device: one integration kernel and one second kernel for all of them. The chain was unconditional. The only way to lower the runs apart was the option `chain-integration=false` of `convert-md-exec-to-gpu`, reached through `MDIR_PIPELINE`. The choice was in neither the log nor the manifest, and `mdir pin` could not write it.

## 2. The key

- **Name.** `integration_chain`, a noun with the noun it qualifies, as `term_streams`, `coupling_step` and `step_graph` are; it names the same thing as the pass option `chain-integration`.
- **Values.** `AUTO`, `ON` and `OFF`, as `towers_shape.pair_roles` (D480), since the choice is on or off.
- **A control key, not an environment variable.** The other recorded choices of `[execution]` (`term_streams`, D449; `coupling_step`, D452) are keys of the control file, which `mdir pin` writes back. So is this one, and it adds no row to `docs/environment.md`.

## 3. The rule

| Request | Target | Value | Reason |
|---|---|---|---|
| `AUTO` | GPU | `ON` | always on a device |
| `ON` | GPU | `ON` | as requested |
| `OFF` | any | `OFF` | as requested |
| `AUTO`, `ON` | CPU | `OFF` | the CPU target has no chain |

1. [measured, D482] The chain was at least as fast as the runs apart on every system measured, including TYK2, where 9.3% of the groups of constraints are scattered; a rule that kept the runs apart above 1% of scattered groups was measured and dropped. The rule is therefore *always on* on a device, with no threshold.
2. [derived] `ON` on the CPU is resolved, not refused, with the reason in the record. This follows `term_streams` and `coupling_step`, whose values that the CPU target cannot take resolve to `SINGLE` and `HOST` with a reason (`"the CPU target runs on one stream"`, `"the CPU target has no device"`). Neither refuses a value for the target.
3. [derived] A GPU program in which no run can chain (velocity Verlet with velocity rescaling has one run before the forces, D482) keeps `ON`, and the record gives `chains: 0`. The value states what the lowering was asked to do. The counts state what it found.

`OFF` adds `chain-integration=false` to `convert-md-exec-to-gpu` in the pipeline. `AUTO` and `ON` leave the pipeline as before, so the default pipeline is unchanged.

## 4. The record

The log line `MDIR: integration_chain {...}` and the manifest's `resolved_choices.integration_chain` give:

- `requested` and `value`;
- `category`: `"rule"`;
- `reason`;
- `inputs`: the target, `deterministic` and `fast_math`;
- `chains`, the number of chains that the lowering made, and `stages`, the number of stages of each, in the order of the lowering. A chain is a run with at least one further stage, so each entry is at least 2. Each function of the program counts its own chains: the first step and the ordinary step of a leapfrog program, for example, are lowered apart;
- `changes_rounding`.

The counts come from the lowering itself. `convert-md-exec-to-gpu` adds a dictionary (`function`, `stages`) to the module's attribute `mdir.integration_chains` for each chain it lowers; a module without a chain has no attribute. `mdir run` takes the attribute off the module once the passes have run, as it does the record of the `md_alg` policies (D408). `mdir check --json` gives the record without the counts, since it does not lower the program.

`changes_rounding` is false where nothing is contracted (the deterministic mode, or `fast_math = false`) and where the value is `OFF`. D482 shows that in the deterministic mode the chain ends in the state of the runs apart, bit for bit. Outside it, contraction may fuse a product of one stage with a sum of the next, as within a run: the rows of OPC water differed in the last digit of one column, and were identical with `fast_math = false`. The record says so: `changes_rounding` is true for `ON` where the kernels are contracted.

`mdir pin MANIFEST` writes `integration_chain = "<value>"` under `[execution]`. Python takes `Execution.integration_chain`; `Program.plan` gives `integration_chain` and `integration_chain_requested`. A key given in Python enters the fingerprint of a checkpoint as the control file's does (D172).

## 5. Tests

- `test/Driver/integration-chain.test` (no device): `mdir check --json` for `AUTO`, `ON` and `OFF` on the GPU and the CPU target, the pipeline (`chain-integration=false` with `OFF` alone), the kernel names of the lowered program for a GPU target (`_chain4_` with `AUTO`, none with `OFF`), and the refusal of a value that is not a choice. On CPU runs, the manifest record validates against `docs/run-manifest.schema.json` and `mdir pin` writes the key; Python's `Execution.integration_chain`.
- `test/Driver/integration-chain-gpu.test`: the Langevin program of `langevin-chain-gpu.test` with `AUTO` and `OFF`. The record gives one chain of four stages, or none, and validates against the schema. The kernels are named so, `mdir pin` writes the value, and in the deterministic mode the two runs end in the same state, bit for bit.
