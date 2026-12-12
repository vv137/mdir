### Fixed

- **Quintic potential switch for Python `Truncation.Switch` on a topology** (#1118). `buildLennardJonesIR` previously lacked a `Truncation::Switch` branch and fell through to the Steinbach--Brooks power force switch (`VFSWITCH`). It now multiplies the Lennard-Jones potential by the quintic switching function $(1 - t)^3(1 + 3t + 6t^2) = 1 - 10t^3 + 15t^4 - 6t^5$ on $t = \mathrm{clamp}((r - r_s)/(r_c - r_s), 0, 1)$, matching `docs/ops.md` and `docs/python-model.md`.
