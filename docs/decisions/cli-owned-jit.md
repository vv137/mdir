# D[cli-owned-jit]

Recorded 2026-11-29.

**`mdir run` uses MDIR's owned host JIT and caches its relocatable host object on disk.** Issue #99. The production run and CLI graph trials enter through the same `compileEntry`. The Python simulation and the candidates of the skin search already use this JIT. The boundary supports ELF x86-64 and AArch64 and refuses unsupported hosts. The former MLIR engine fallback is removed.

The entry keeps the `_mlir_<entry>` packed wrapper, called as
`void(void **)`. The JIT loads the runtime libraries permanently and adds
their search generators and a current-process generator. The driver's symbol
map is preserved, including the choice of checkpoint callback when the program
writes forces. GDB and perf listeners are registered, with Intel used when
perf is unavailable. The CLI had no object-dump option, and the runtimes
use no MLIR engine init/destroy protocol. The JIT registers symbols before
initialization runs global constructors that load GPU kernels. The engine
outlives the entry call and its `mdrtFinish`, checkpoint and frame waits,
trajectory close, and manifest completion. Engine destruction runs
deinitialization before releasing its linked code.

The JIT looks up the lowered module's host object using D212 and D397.
On a miss, it runs the LLVM optimization pipeline (D269) and generates the
object. Both front ends use the string `host-opt=<level>`, prefixed with
`pre-RA-sched=fast ` when LLVM exposes that option. The cache key also
records the scheduler in force. The CLI honors the scheduler from the
command line and restores its previous state after entry lookup or on
an earlier error (#829). Sharing an entry also requires identical lowered
modules and equal build salts. The CLI executable and Python extension
normally have different ELF build IDs.

The log adds
`; host objects {compiled} compiled, {hits} read, {stored} stored, {saved:.2f} s saved`
after any GPU module counts and before any skin search counts. The
manifest's `compile_cache` adds `host_compiled`, `host_read`,
`host_stored`, `host_rejected`, `host_saved_seconds`, and
`host_compile_seconds`. The counts are reported with the cache off as
well. The regression tests exercise cache off, cold, warm, and a changed
LLVM option on both targets in both precisions.

*Measured.* Two jobs interleaved `main` and the branch on an RTX 4090
in mixed precision. Compile times come from `MDIR: compiled in`, with
warm times averaged over the warm runs. Step times come from the log's
rate past the middle of the run. Each pair gives `main` and the branch.

| System | Particles | Cold compile (s) | Warm compile (s) | Step time (ms) |
|---|---:|---:|---:|---:|
| Dipeptide in water, PME, NVT | 1,168 | 7.15 / 7.05 | 5.16 / 2.84 | 0.057 / 0.057 |
| JAC, NPT | 23,558 | 19.2 / 18.7 | 13.1 / 6.9 | 0.130 / 0.130 |
| Factor IX, NPT | 90,906 | 19.4 / 19.8 | 13.7 / 7.3 | 0.29–0.30 on both |
| Cellulose, NPT | 408,609 | 15.4 / 15.1 | 11.2 / 5.5 | 1.15–1.19 on both |

Cold compile times were unchanged, and step times agreed within the
run-to-run spread. A warm compile skips host code generation, saving about
5 to 6 s on the Amber systems. The warm dipeptide run read one host object
and reported 2.16 s saved.

One program for fresh and continued runs (#153) still needs an entry
that accepts fresh or restored state, including any available forces and
the continuation counters, and selects the initialization path at run
time. Both invocations would need to build the same module and use the
same lowering options to share an object. The CLI still lowers on each
invocation. Reusing code before lowering would also need a D236-style
key for the effective pipeline after `MDIR_PIPELINE`. Coordinating the
process-wide scheduler option across compilation threads remains
separate work.
