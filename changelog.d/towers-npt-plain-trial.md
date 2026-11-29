### Changed

- Time the plain TOWERS force kernel (`towers_force`) in pressure-coupled setup trials whenever the program has a plain force-only pair region, falling back to `towers_force_virial` only when every step evaluates the fused virial (e.g., coupling interval 2 or less), and omit forced `nvvm.minctasm > 1` on `towers_force_virial`. Improves TOWERS NPT throughput by +3.4% on the 34,779-atom hexagonal cell and +8.4%–+8.5% on JAC and Factor IX while cutting cold NPT setup trial time by 20%–34% (D[towers-npt-plain-trial]).
