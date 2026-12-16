### Added

- **`[execution] integration_chain`** (D[integration-chain-choice], #1153). `"AUTO"` (default), `"ON"` or `"OFF"`. Whether a device chains consecutive integration runs of a step into one pair of kernels (D482). `AUTO` is a rule: on, on a device; the CPU target has no chain. `OFF` lowers the runs apart. The choice is recorded in the log (`MDIR: integration_chain`), the manifest (`resolved_choices.integration_chain`, with the number of chains and the stages of each) and `mdir check --json`, and `mdir pin` writes it. In Python, `Execution.integration_chain`.
