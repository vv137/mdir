### Fixed

- `mdir run --continue` now treats a minimization checkpoint that stopped early—by reaching `force_tolerance` (including at step 0) or shrinking below the step floor (D274)—as complete with exit status 0, recording `/parameters/mdir/minimization_stop` in the checkpoint, and refuses an unstopped short minimization without citing `checkpoint_interval` (D[continue-converged-minimization], #1034).
