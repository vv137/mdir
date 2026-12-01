# D[device-faults-alone]

Recorded 2026-12-02.

**A test whose kernel fails on purpose has the device to itself.** It
declares `DEVICE-FAULTS: <reason>`. The suite's test format
(`DeviceShTest` in `test/mdir_lit.py`) runs it while no other test that
needs the GPU runs, and starts none beside it. Issues #1086 and #1028.

*Cause.* On an RTX 4090 with the driver 595.45.04, several processes
time-sliced on the device, a kernel that fails in one process ended the
context of another process. The kernel log shows Xid 43 for the faulting
process and Xid 109, `CTX SWITCH TIMEOUT`, for the other one. The other
process reports `CUDA_ERROR_LAUNCH_FAILED` at its next wait, with the last
kernel it launched. `bonded-workunit-range-gpu.test` makes seven kernels
trap on purpose, to check the overflow checks of the bonded words. In
suites with 12 or 16 tests at once, `barostat-rigid-gpu.test`,
`barostat-ff19sb-gpu.test`, and `compile-cache-search-gpu.test` failed in
this way about once a suite. In four suites on a shared RTX 4090, the
failure fell within seconds of an Xid 109, inside the trapping test's burst
of Xid 43 (matched by time, not by pid). Each test passed when it ran
alone.

*Evidence.* RTX 4090:

- Six loops of `barostat-rigid-gpu`'s two runs beside a loop of the
  trapping script: 259 traps; 269 of 351 runs failed. Each failed run had
  an Xid 109 for its process, and no Xid 109 named another process.
- Loops of these victims (rigid in double and mixed precision, with and
  without `MDRT_WAIT=1`, and a larger system) alone: 0 of 286 runs failed,
  and the device logged no Xid. Beside the trapping loop: 118 of 268 runs
  failed, with 118 Xid 109 and 175 traps.
- Under `MDRT_WAIT=1`, the kernel in flight at the failure was the loop
  over pairs, the longest kernel of a step, not the PME gather that the
  reports had named.
- Runs in mixed precision failed less often than those in double precision
  (11 of 41 against 61 of 94); a larger system in mixed precision, 4 of 60.
  A likely reading, not measured directly: the longer a process's kernels,
  the more often it is the one on the device when another fails.

*Lock.* Every test that needs CUDA takes a lock of the build tree's
`test/` directory with flock(2): shared, or exclusive for a faulting test.
A second lock, a gate, keeps new tests from taking the shared lock while a
faulting test waits, so that the faulting test is not passed over until
the suite ends. The locks hold for every way the tests run: `check-mdir`,
the helpers of a machine, and `lit` on single tests. They order the tests
of one build tree. Another suite on the same device is kept off it by the
lock of the device ([workflow.md](../workflow.md)).

*Marked tests.* `bonded-workunit-range-gpu.test` (seven traps),
`frame-writer-fault-gpu.test` (three), and `step-graph-npt-gpu.test`: its
two runs of a crushed cell stop the run on a device fault. A full suite of
the change on RTX 4090, run before the last of these was marked, logged
twelve Xid 43 and no Xid 109. Two of the twelve came from the crushed
cell, and they occurred within the same minute.

*Alternatives.*

- Running the faulting tests in a second pass after the suite would hold
  only for `check-mdir`, not for `lit` given a directory.
- Fewer tests at once would make the failures rarer, but would not remove
  them.
- Making the overflow checks report through a flag instead of a trap
  would change what a run does on overflow. That is a separate decision.
