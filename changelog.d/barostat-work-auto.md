### Changed

- **`[barostat] work = "AUTO"` is the default** (#1084). `work` chooses the closing steps of a C-rescale period as well as the count of the work. `AUTO` keeps `TROTTER` where the gain $G_P$ of one scaling on the pressure of the bonds that are not constrained is at most 0.5, and takes `EXACT` above it.
  - On flexible TIP3P water at 1 fs, $\tau_P$ 1 ps, and interval 50 ($G_P$ = 1.22), `TROTTER` sampled 2.2 K too warm. Below 0.61 no bias was resolved.
  - `mdir check` and the log give $G_P$ and warn above 0.5 under a Trotter count and above 1.0 under any count, naming the fixes. They never refuse.
  - The choice is recorded in the log, the manifest (`resolved_choices.barostat_work`), and `mdir check --json`, and `mdir pin` writes it. In Python, `BarostatWork.Auto` is the default.
  - The checkpoint's fingerprint holds the resolved work. A continuation that would take other closing steps is another run, which `--continue` refuses. A checkpoint of before, with no entry, is read as `TROTTER`, its default then.
  - Constrained runs keep `TROTTER`. The programs of the NPT systems of the suite are unchanged, and so are their rates (docs/dynamics.md, Section 2.4; white paper, Section 6.4).
