### Fixed

- TOWERS specialization no longer rejects schedules whose inlined single-trip loops place multiple force evaluations in the same block (such as continuations with `[thermostat] interval = 2` and `energy_interval = 4`) as having multiple physical exclusion corrections (#1024).
