# References

Last updated: 2026-11-15.

This document lists the literature behind the methods, algorithms,
derivations, force fields, and formats that the MDIR documentation and
source code name.

**How to cite.** A document cites an entry by its key in brackets, linked
to the entry: [[Bussi2007]](references.md#bussi2007). A comment in the
source code cites the key or the short form "Bussi et al., J. Chem. Phys.
126, 014101 (2007)". A key is usually the family name of the first author
and the year of publication, written in ASCII; a book by two authors is
keyed by both names, and a manual by the name of the program.

**Verification.** The bibliographic data of every entry was checked on
2026-09-29, or on the day a later entry was added, against a primary
source: the Crossref record of the DOI, the DataCite record for a Zenodo
DOI, or the page of the publisher. An entry
whose data could not be checked is marked **UNVERIFIED**, with the reason.
Authors are listed in full up to six; beyond six, the first three are
followed by "et al."

Entries are sorted by key.

### Abraham2015

M. J. Abraham, T. Murtola, R. Schulz, S. Páll, J. C. Smith, B. Hess,
E. Lindahl, "GROMACS: High performance molecular simulations through
multi-level parallelism from laptops to supercomputers," *SoftwareX*
**1–2**, 19–25 (2015).
[doi:10.1016/j.softx.2015.06.001](https://doi.org/10.1016/j.softx.2015.06.001)

Used for: identifying GROMACS, a reference engine for validation and a
system discussed in [prior-art.md](prior-art.md); the steepest descent of GROMACS,
which gives a step whose constraints fail an infinite energy
(D259).

### AllenTildesley2017

M. P. Allen, D. J. Tildesley, *Computer Simulation of Liquids*, 2nd ed.
(Oxford University Press, Oxford, 2017).
[doi:10.1093/oso/9780198803195.001.0001](https://doi.org/10.1093/oso/9780198803195.001.0001)

Used for: textbook treatment of periodic boundaries and the minimum image
convention, cell (linked) lists, Verlet neighbor lists and the half-skin
displacement criterion for rebuilding them, the long-range correction for
dispersion, and velocities drawn from the Maxwell–Boltzmann distribution.

### Andersen1983

H. C. Andersen, "Rattle: A 'velocity' version of the shake algorithm for
molecular dynamics calculations," *J. Comput. Phys.* **52**, 24–34 (1983).
[doi:10.1016/0021-9991(83)90014-1](https://doi.org/10.1016/0021-9991(83)90014-1)

Used for: RATTLE, the velocity constraints under velocity Verlet (M1).

### Anderson2020

J. A. Anderson, J. Glaser, S. C. Glotzer, "HOOMD-blue: A Python package
for high-performance molecular dynamics and hard particle Monte Carlo
simulations," *Comput. Mater. Sci.* **173**, 109363 (2020).
[doi:10.1016/j.commatsci.2019.109363](https://doi.org/10.1016/j.commatsci.2019.109363)

Used for: identifying HOOMD-blue, a system discussed in
[prior-art.md](prior-art.md).

### Ballenegger2012

V. Ballenegger, J. J. Cerdà, C. Holm, "How to convert SPME to P3M:
influence functions and error estimates," *J. Chem. Theory Comput.* **8**,
936–947 (2012).
[doi:10.1021/ct2001792](https://doi.org/10.1021/ct2001792)

Used for: influence functions of mesh Ewald other than that of smooth
particle mesh Ewald: `influence = "OPTIMAL"` is its eq. 4.2, a factor for
each edge, and `influence = "P3M"` its eq. 2.28, optimal for the forces of
analytic differentiation (pme.md, Section 1.1; D304).

### Barker1973

J. A. Barker, R. O. Watts, "Monte Carlo studies of the dielectric
properties of water-like models," *Mol. Phys.* **26**, 789–792 (1973).
[doi:10.1080/00268977300102101](https://doi.org/10.1080/00268977300102101)

Used for: the reaction field of a dielectric continuum beyond the cutoff
(D140).

### Barnett2019

A. H. Barnett, J. Magland, L. af Klinteberg, "A parallel nonuniform fast
Fourier transform library based on an "exponential of semicircle" kernel,"
*SIAM J. Sci. Comput.* **41**, C479–C504 (2019).
[doi:10.1137/18M120885X](https://doi.org/10.1137/18M120885X)

Used for: the "exponential of semicircle" kernel
$e^{c(\sqrt{1-x^2}-1)}$, a closed form close to the prolate spheroidal wave
function, named as the alternative to the PSWF for the spreading of ESP and
not measured (issue #334, D266).

### Batatia2022

I. Batatia, D. P. Kovács, G. N. C. Simm, C. Ortner, G. Csányi, "MACE:
Higher order equivariant message passing neural networks for fast and
accurate force fields," *Advances in Neural Information Processing
Systems* **35**, 11423–11436 (2022); arXiv:2206.07697.
[doi:10.48550/arXiv.2206.07697](https://doi.org/10.48550/arXiv.2206.07697)

Used for: MACE, the architecture of ML4's second baseline
(docs/ml4-baselines.md, D286).

### Batatia2025

I. Batatia, P. Benner, Y. Chiang, et al., "A foundation model for
atomistic materials chemistry," *J. Chem. Phys.* **163**, 184110 (2025).
[doi:10.1063/5.0297006](https://doi.org/10.1063/5.0297006)

Used for: MACE-MP-0, the alternative MACE of ML4's baselines
(docs/ml4-baselines.md).

### Batzner2022

S. Batzner, A. Musaelian, L. Sun, et al., "E(3)-equivariant graph neural
networks for data-efficient and accurate interatomic potentials," *Nat.
Commun.* **13**, 2453 (2022).
[doi:10.1038/s41467-022-29939-5](https://doi.org/10.1038/s41467-022-29939-5)

Used for: NequIP, the architecture; the `nequip` package that implements it
also evaluates the Allegro model of ML1 (docs/metatomic-ml1.md).

### Berendsen1984

H. J. C. Berendsen, J. P. M. Postma, W. F. van Gunsteren, A. DiNola,
J. R. Haak, "Molecular dynamics with coupling to an external bath,"
*J. Chem. Phys.* **81**, 3684–3690 (1984).
[doi:10.1063/1.448118](https://doi.org/10.1063/1.448118)

Used for: the Berendsen barostat, which stochastic cell rescaling extends
with a noise term.

### Bernetti2020

M. Bernetti, G. Bussi, "Pressure control using stochastic cell
rescaling," *J. Chem. Phys.* **153**, 114107 (2020).
[doi:10.1063/5.0020514](https://doi.org/10.1063/5.0020514)

Used for: stochastic cell rescaling, the barostat of M1 (D50, D72); its
integrators, the cost of evaluating after a scaling, the effective energy,
and the dependence on the period of coupling (D77).

### Berthelot1898

D. Berthelot, "Sur le mélange des gaz," *C. R. Hebd. Séances Acad. Sci.*
**126**, 1703–1706 (1898). No DOI.

**UNVERIFIED**: the volume (Gallica, ark:/12148/bpt6k3082d) was located,
but the pages could not be opened to check the title and page range.

Used for: the geometric mean of the energy parameter in the
Lorentz–Berthelot mixing rule.

### Beutler1994

T. C. Beutler, A. E. Mark, R. C. van Schaik, P. R. Gerber,
W. F. van Gunsteren, "Avoiding singularities and numerical instabilities
in free energy calculations based on molecular simulations," *Chem. Phys.
Lett.* **222**(6), 529–539 (1994).
[doi:10.1016/0009-2614(94)00397-1](https://doi.org/10.1016/0009-2614(94)00397-1)

Used for: the soft-core Lennard-Jones of the pairs that [free_energy] decouples (D161).

### BIPM2019

Bureau International des Poids et Mesures, *The International System of
Units (SI)*, SI Brochure, 9th ed. (2019), ISBN 978-92-822-2272-0.
[doi:10.59161/AUEZ1291](https://doi.org/10.59161/AUEZ1291)

Used for: the exact SI defining elementary charge, Boltzmann constant and
Avogadro constant in the single public physical-constants header.

### Bik2022

A. Bik, P. Koanantakool, T. Shpeisman, N. Vasilache, B. Zheng,
F. Kjolstad, "Compiler support for sparse tensor computations in MLIR,"
*ACM Trans. Archit. Code Optim.* **19**(4), 1–25 (2022).
[doi:10.1145/3544559](https://doi.org/10.1145/3544559)

Used for: properties of a collection (ordered, unique levels) stated in
its type, with a change of them only through an explicit conversion op:
the precedent of the layout contract of `!mdrt.neighbors` and of
`md_exec.weaken_neighbors` (D413, #881). Unlike its
encoding, the type of a neighbor structure keeps the storage choices
out: they are attributes of the build.

### Blackman2021

D. Blackman, S. Vigna, "Scrambled linear pseudorandom number generators,"
*ACM Trans. Math. Softw.* **47**(4), 1–32 (2021).
[doi:10.1145/3460772](https://doi.org/10.1145/3460772)

Used for: xoshiro256\*\*, the generator of the initial velocities in the
driver.

### Blondel1996

A. Blondel, M. Karplus, "New formulation for derivatives of torsion
angles and improper torsion angles in molecular mechanics: Elimination of
singularities," *J. Comput. Chem.* **17**, 1132–1141 (1996).
[doi:10.1002/(SICI)1096-987X(19960715)17:9&lt;1132::AID-JCC5&gt;3.0.CO;2-T](https://doi.org/10.1002/(SICI)1096-987X(19960715)17:9%3C1132::AID-JCC5%3E3.0.CO;2-T)

Used for: the derivative of a dihedral with respect to the positions of
its four particles, which has no singularity where three particles are
in line.

### Bondi1964

A. Bondi, "van der Waals volumes and radii," *J. Phys. Chem.* **68**,
441–451 (1964).
[doi:10.1021/j100785a001](https://doi.org/10.1021/j100785a001)

### BoxMuller1958

G. E. P. Box, M. E. Muller, "A note on the generation of random normal
deviates," *Ann. Math. Stat.* **29**, 610–611 (1958).
[doi:10.1214/aoms/1177706645](https://doi.org/10.1214/aoms/1177706645)

Used for: normal deviates from uniform ones, for the initial velocities
and the thermostat.

### Brunken2025

C. Brunken, O. Peltre, H. Chomet, et al., "Machine learning interatomic
potentials: library for efficient training, model development and
simulation of molecular systems," arXiv:2505.22397 (2025).
[doi:10.48550/arXiv.2505.22397](https://doi.org/10.48550/arXiv.2505.22397)

Used for: related work, a library of learned potentials (MACE, NequIP,
ViSNet) with wrappers for ASE and JAX MD.


### Brooks1983

B. R. Brooks, R. E. Bruccoleri, B. D. Olafson, D. J. States,
S. Swaminathan, M. Karplus, "CHARMM: A program for macromolecular energy,
minimization, and dynamics," *J. Comput. Chem.* **4**, 187–217 (1983).
[doi:10.1002/jcc.540040211](https://doi.org/10.1002/jcc.540040211)

Used for: the squared-distance switching potential (VSWITCH).

### Bussi2007

G. Bussi, D. Donadio, M. Parrinello, "Canonical sampling through velocity
rescaling," *J. Chem. Phys.* **126**, 014101 (2007).
[doi:10.1063/1.2408420](https://doi.org/10.1063/1.2408420)

Used for: stochastic velocity rescaling, the thermostat of M1 (D50).

### Bussi2009

G. Bussi, T. Zykova-Timan, M. Parrinello, "Isothermal-isobaric molecular
dynamics using stochastic velocity rescaling," *J. Chem. Phys.* **130**,
074101 (2009).
[doi:10.1063/1.3073889](https://doi.org/10.1063/1.3073889)

Used for: the second-order barostat that M1 considered and did not take
(D50).

### Cerutti2024

D. S. Cerutti, R. Wiewiora, S. Boothroyd, W. Sherman,
"STORMM: Structure and topology replica molecular mechanics for chemical
simulations," *J. Chem. Phys.* **161**, 032501 (2024).
[doi:10.1063/5.0211032](https://doi.org/10.1063/5.0211032)

Used for: atom-local valence work units, overlapping imports, and single-owner
energy accounting (Section IV B, Figures 3–6 and Tables IV–V). Section 8 derives
the MDIR bonded force scale and range.

### Chaitin1982

G. J. Chaitin, "Register allocation & spilling via graph coloring,"
*SIGPLAN Notices* **17**(6), 98–101 (1982).
[doi:10.1145/872726.806984](https://doi.org/10.1145/872726.806984)

Used for: the interference of buffers that are live at one point, and the
coloring that bounds their sharing of allocations
(D412).

### Chodera2007

J. D. Chodera, W. C. Swope, J. W. Pitera, C. Seok, K. A. Dill, "Use of the
weighted histogram analysis method for the analysis of simulated and
parallel tempering simulations," *J. Chem. Theory Comput.* **3**(1),
26–41 (2007).
[doi:10.1021/ct0502864](https://doi.org/10.1021/ct0502864)

Used for: the statistical inefficiency by which `scripts/free-energy.py` spaces its samples (D161).

### Clenshaw1955

C. W. Clenshaw, "A note on the summation of Chebyshev series,"
*Math. Tables Aids Comput.* **9**(51), 118–120 (1955) (the journal is now
*Mathematics of Computation*).
[doi:10.1090/S0025-5718-1955-0071856-0](https://doi.org/10.1090/S0025-5718-1955-0071856-0)

Used for: the recurrence by which `md.chebyshev` is evaluated (D280).

### CRCHandbook

"Concentrative properties of aqueous solutions: density, refractive
index, freezing point depression, and viscosity," in *CRC Handbook of
Chemistry and Physics* (CRC Press, Boca Raton). No DOI.

**UNVERIFIED**: the copy of the table that was read carries no edition or
page, and the edition could not be identified; the table gives its
densities, at 20 °C, after [SohnelNovotny1985](#sohnelnovotny1985).

Used for: the molality of KCl(aq) at a given molarity, by which
`examples/kcl-osmotic` takes the osmotic coefficient of
[HamerWu1972](#hamerwu1972) at the concentration of its runs (#140).

### CUB

NVIDIA, "CUB," the block, warp, and device primitives of the CUDA C++ Core
Libraries (CCCL), version 3.2.0 as shipped with CUDA 13.2 (`CUB_VERSION`
300200), under the 3-clause BSD license: `cub::BlockHistogram` with the
algorithm `BLOCK_HISTO_ATOMIC`, `cub/block/block_histogram.cuh` and
`cub/block/specializations/block_histogram_atomic.cuh`; `cub::WarpScan`
(`cub/warp/specializations/warp_scan_shfl.cuh`), `cub::BlockScan` with
the algorithm `BLOCK_SCAN_WARP_SCANS`
(`cub/block/specializations/block_scan_warp_scans.cuh`), and the single
pass of `cub::DeviceScan` with decoupled look-back
(`cub/agent/single_pass_scan_operators.cuh`). No paper;
[github.com/NVIDIA/cccl](https://github.com/NVIDIA/cccl) (read 2026-10-18,
against the headers of CUDA 13.2).

Used for: the privatized scatter-accumulate of a device, a sum of a block
in block memory and one atomic for each index (D285,
[device-primitives.md](device-primitives.md)); the plan of lowering
strategies after CUB's primitives (#415); the warp compaction, the warp and
block scans, and the scans of counting sorts of the shared emitters
(D296, [device-primitives.md](device-primitives.md),
Section 4).

### MerrillGarland2016

D. Merrill and M. Garland, *Single-pass Parallel Prefix Scan with Decoupled
Look-back*, NVIDIA Technical Report NVR-2016-002 (March 2016).
[NVIDIA Research](https://research.nvidia.com/sites/default/files/pubs/2016-03_Single-pass-Parallel-Prefix/nvr-2016-002.pdf)

Used for: the device scan strategy with dynamically assigned tiles, aggregate
and prefix descriptors, and decoupled look-back (D321).

### CUDAGuideL2

NVIDIA, *CUDA Programming Guide*, Section 4.14, "L2 Cache Control"
(the set-aside of L2 for persisting accesses, the access policy window of a
stream with `hitRatio`, `hitProp`, and `missProp`, and the reset of
persisting lines), last updated 2026-09-10. No paper;
[docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/l2-cache-control.html](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/l2-cache-control.html)
(read 2026-10-18).

Used for: the L2 access policy window measured and not adopted in #434
([device-primitives.md](device-primitives.md), Section 3).

### CUDAGuideMath

NVIDIA, *CUDA Programming Guide*, version 13.5, Section 5.6,
"Floating-Point Computation" (the maximum errors of the functions of the
CUDA Math API in single and double precision, and of the intrinsics). No
paper;
[docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/mathematical-functions.html](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/mathematical-functions.html)
(read 2026-12-16).

Used for: the ulp bounds of `logf` (1), `sinf` and `cosf` (2) that the
binary32 noise takes, and the absolute error of `__logf`, `__sinf`, and
`__cosf`, which it does not take (D484).

### CuFFTDxExamples

NVIDIA, *cuFFTDx Examples*, "3D Convolution Examples," entry
`convolution_3d_r2c`. [NVIDIA documentation](https://docs.nvidia.com/cuda/cufftdx/examples.html)

Used for: the axis order of a real three-dimensional convolution.

### CurtisPowellReid1974

A. R. Curtis, M. J. D. Powell, J. K. Reid, "On the estimation of sparse
Jacobian matrices," *IMA J. Appl. Math.* **13**, 117–119 (1974).
[doi:10.1093/imamat/13.1.117](https://doi.org/10.1093/imamat/13.1.117)

Used for: the seeds of the derivatives in the tables of the Lennard-Jones,
groups of pairs of types that share no row, one field of the particles for
each group (D230).

### Darden1993

T. Darden, D. York, L. Pedersen, "Particle mesh Ewald: An N⋅log(N)
method for Ewald sums in large systems," *J. Chem. Phys.* **98**,
10089–10092 (1993).
[doi:10.1063/1.464397](https://doi.org/10.1063/1.464397)

Used for: particle mesh Ewald (M1).

### Daw1984

M. S. Daw, M. I. Baskes, "Embedded-atom method: Derivation and
application to impurities, surfaces, and other defects in metals,"
*Phys. Rev. B* **29**, 6443–6453 (1984).
[doi:10.1103/PhysRevB.29.6443](https://doi.org/10.1103/PhysRevB.29.6443)

Used for: the embedded-atom method (EAM), the example of a many-body
potential with several stages.

### deBuyl2014

P. de Buyl, P. H. Colberg, F. Höfling, "H5MD: A structured, efficient, and
portable file format for molecular data," *Comput. Phys. Commun.* **185**,
1546–1553 (2014).
[doi:10.1016/j.cpc.2014.01.018](https://doi.org/10.1016/j.cpc.2014.01.018)

Used for: H5MD, the format of checkpoints (D26).

### deJong2013

D. H. de Jong, G. Singh, W. F. D. Bennett, et al., "Improved parameters
for the Martini coarse-grained protein force field," *J. Chem. Theory
Comput.* **9**, 687–697 (2013).
[doi:10.1021/ct300646g](https://doi.org/10.1021/ct300646g)

Used for: Martini 2.2, the force field of the first target of M1 (D46),
now deferred (D53).

### DesernoHolm1998

M. Deserno, C. Holm, "How to mesh up Ewald sums. II. An accurate error
estimate for the particle–particle–particle-mesh algorithm," *J. Chem.
Phys.* **109**, 7694–7701 (1998).
[doi:10.1063/1.477415](https://doi.org/10.1063/1.477415)

Used for: the rms force error of the mesh of particle mesh Ewald, the
error functional $Q$ of analytic differentiation over charges at
uncorrelated places, which `mdir check` evaluates for `coulomb_cutoff`
(pme.md, Section 4; D[coulomb-cutoff]).

### Dickson2022

C. J. Dickson, R. C. Walker, I. R. Gould, "Lipid21: Complex lipid membrane
simulations with AMBER," *J. Chem. Theory Comput.* **18**, 1726–1736
(2022).
[doi:10.1021/acs.jctc.1c01217](https://doi.org/10.1021/acs.jctc.1c01217)

Used for: Lipid21, the force field of the POPC bilayer on which the
semi-isotropic barostat is compared with GROMACS (D119).

### Eastman2017

P. Eastman, J. Swails, J. D. Chodera, et al., "OpenMM 7: Rapid
development of high performance algorithms for molecular dynamics,"
*PLoS Comput. Biol.* **13**, e1005659 (2017).
[doi:10.1371/journal.pcbi.1005659](https://doi.org/10.1371/journal.pcbi.1005659)

Used for: identifying OpenMM, whose custom forces define the syntax of
energy expressions (D22) and which is discussed in
[prior-art.md](prior-art.md).

### Ermak1978

D. L. Ermak, J. A. McCammon, "Brownian dynamics with hydrodynamic
interactions," *J. Chem. Phys.* **69**, 1352–1360 (1978).
[doi:10.1063/1.436761](https://doi.org/10.1063/1.436761)

Used for: the step of Brownian dynamics without hydrodynamic
interactions, `integrator = "BROWNIAN"` (D163b).

### deBoor2001

C. de Boor, *A Practical Guide to Splines*, revised edition,
Applied Mathematical Sciences **27**, Springer, New York (2001).
ISBN 978-0-387-95366-3.
[Publisher record](https://link.springer.com/book/9780387953663)

Used for: the common cardinal B-spline recurrence and independent
truncated-power reference for particle-grid windows (D390).

### Essmann1995

U. Essmann, L. Perera, M. L. Berkowitz, T. Darden, H. Lee, L. G. Pedersen,
"A smooth particle mesh Ewald method," *J. Chem. Phys.* **103**,
8577–8593 (1995).
[doi:10.1063/1.470117](https://doi.org/10.1063/1.470117)

Used for: smooth particle mesh Ewald, with B-spline charge spreading, the
influence function, and the reciprocal virial (M1); its sum for the
dispersion, 1/r⁶ (Section 5 of the paper), for `lennard_jones = "PME"`
(D162).

### Ewald1921

P. P. Ewald, "Die Berechnung optischer und elektrostatischer
Gitterpotentiale," *Ann. Phys.* **369**, 253–287 (1921).
[doi:10.1002/andp.19213690304](https://doi.org/10.1002/andp.19213690304)

Used for: the Ewald sum, of which particle mesh Ewald is a fast
evaluation, and against which it is validated.

### Fan2021

Z. Fan, Z. Zeng, C. Zhang, et al., "Neuroevolution machine learning
potentials: Combining high accuracy and low cost in atomistic simulations
and application to heat transport," *Phys. Rev. B* **104**, 104309 (2021).
[doi:10.1103/PhysRevB.104.104309](https://doi.org/10.1103/PhysRevB.104.104309)

Used for: the neuroevolution potential (NEP), its radial and angular
descriptors and its per-species network ([nep.md](nep.md), D356).

### Fan2022

Z. Fan, "Improving the accuracy of the neuroevolution machine learning
potential for multi-component systems," *J. Phys.: Condens. Matter*
**34**, 125902 (2022).
[doi:10.1088/1361-648X/ac462b](https://doi.org/10.1088/1361-648X/ac462b)

Used for: the radial functions of NEP that depend on the pair of species,
and the angular descriptors as squared moments of spherical harmonics
([nep.md](nep.md), D356).

### Fan2022GPUMD

Z. Fan, Y. Wang, P. Ying, et al., "GPUMD: A package for constructing
accurate machine-learned potentials and performing highly efficient
atomistic simulations," *J. Chem. Phys.* **157**, 114801 (2022).
[doi:10.1063/5.0106617](https://doi.org/10.1063/5.0106617)

Used for: GPUMD, the reference program of NEP models and their file
`nep.txt`, and the 4-body and 5-body descriptors of NEP ([nep.md](nep.md),
D356).

### Fan2024

Z. Fan, Y. Xiao, Y. Wang, et al., "Combining linear-scaling quantum
transport and machine-learning molecular dynamics to study thermal and
electronic transports in complex materials," *J. Phys.: Condens. Matter*
**36**, 245901 (2024).
[doi:10.1088/1361-648X/ad31c2](https://doi.org/10.1088/1361-648X/ad31c2)

Used for: the NEP4 model of carbon of GPUMD (`C_2024_NEP4.txt`), a model
of the validation of MDIR's NEP term ([nep.md](nep.md), Sections 8 and 11,
D356).

### Fan2026

Z. Fan, B. Tang, E. Berger, et al., "qNEP: A highly efficient
neuroevolution potential with dynamic charges for large-scale atomistic
simulations," *J. Chem. Theory Comput.* **22**, 4787–4801 (2026).
[doi:10.1021/acs.jctc.6c00146](https://doi.org/10.1021/acs.jctc.6c00146)

Used for: qNEP, NEP with charges that the network predicts and an
electrostatic sum over them ([nep.md](nep.md), Section 9, D356).

### Fennell2006

C. J. Fennell, J. D. Gezelter, "Is the Ewald summation still necessary?
Pairwise alternatives to the accepted standard for long-range
electrostatics," *J. Chem. Phys.* **124**, 234104 (2006).
[doi:10.1063/1.2206581](https://doi.org/10.1063/1.2206581)

Used for: damped shifted force electrostatics, a cutoff-based
alternative named in the design review.

### Finnis1984

M. W. Finnis, J. E. Sinclair, "A simple empirical N-body potential for
transition metals," *Philos. Mag. A* **50**, 45–55 (1984).
[doi:10.1080/01418618408244210](https://doi.org/10.1080/01418618408244210)

Used for: the analytic form of the embedded-atom potential on which EAM
on domains is validated (D279): a density of pairs
$(r - d)^2$, an embedding $-A\sqrt\rho$, and a pair term
$(r - c)^2(c_0 + c_1r + c_2r^2)$, each zero with its slope at its cutoff.

### Fuchs2025

P. Fuchs, W. Chen, S. Thaler, J. Zavadlav, "chemtrain-deploy: A parallel
and scalable framework for machine learning potentials in million-atom
MD simulations," *J. Chem. Theory Comput.* **21**(15), 7550–7560 (2025).
[doi:10.1021/acs.jctc.5c00996](https://doi.org/10.1021/acs.jctc.5c00996)

Used for: related work, the deployment of potentials defined in JAX
inside LAMMPS on several GPUs.

### Fukunishi2002

H. Fukunishi, O. Watanabe, S. Takada, "On the Hamiltonian replica
exchange method for efficient sampling of biomolecular systems:
Application to protein structure prediction," *J. Chem. Phys.* **116**,
9058–9067 (2002).
[doi:10.1063/1.1472510](https://doi.org/10.1063/1.1472510)

Used for: Hamiltonian replica exchange, a protocol of `ensemble`.

### Galtsov2025

I. S. Galtsov, R. V. Muratov, G. V. Vyskvarko, S. A. Murzov, S. A.
Dyachkov, P. R. Levashov, "MDcraft -- a modern molecular dynamics
simulation package with machine learning potentials support,"
arXiv:2511.22951 (2025).
[doi:10.48550/arXiv.2511.22951](https://doi.org/10.48550/arXiv.2511.22951)

Used for: related work, an engine with a Python interface over a core in
C++, parallel with MPI, that runs learned potentials.

### Geiger2022

M. Geiger, T. Smidt, "e3nn: Euclidean Neural Networks,"
arXiv:2207.09453 (2022).
[doi:10.48550/arXiv.2207.09453](https://doi.org/10.48550/arXiv.2207.09453)

Used for: the notation of the irreducible representations of O(3) that
the components of a field of features carry, `M x l p`, and their order
and layout (D289).

### Gomez2022

Y. K. Gomez, A. M. Natale, J. Lincoff, C. W. Wolgemuth, J. M. Rosenberg,
M. Grabe, "Taking the Monte-Carlo gamble: How not to buckle under the
pressure!," *J. Comput. Chem.* **43**, 431–434 (2022).
[doi:10.1002/jcc.26798](https://doi.org/10.1002/jcc.26798)

Used for: a Monte Carlo barostat accepts a scaling by the change of the
energy, which jumps where a pair crosses a truncated cutoff, and the
pressure of the virial does not see the jump; the volumes of the two
differ unless the correction for the dispersion accounts for it.

### GomezLuna2013

J. Gómez-Luna, J. M. González-Linares, J. I. Benavides Benítez, N. Guil
Mata, "Performance modeling of atomic additions on GPU scratchpad memory,"
*IEEE Trans. Parallel Distrib. Syst.* **24**(11), 2273–2282 (2013).
[doi:10.1109/TPDS.2012.319](https://doi.org/10.1109/TPDS.2012.319)

Used for: the cost of privatized sums in block memory, the model behind
the privatized scatter-accumulate (D285,
[device-primitives.md](device-primitives.md)).

### Govindaraju2008

N. K. Govindaraju, B. Lloyd, Y. Dotsenko, B. Smith, J. Manferdelli,
"High Performance Discrete Fourier Transforms on Graphics Processors,"
*SC 2008, International Conference for High Performance Computing,
Networking, Storage and Analysis*, 1–12 (2008).
[doi:10.1109/SC.2008.5213922](https://doi.org/10.1109/SC.2008.5213922)

Used for: hierarchical Stockham transforms, shared exchanges, coalesced
strided axes, and real packing (Sections III.B, IV.B–D, and IV.G).

### Graefe1993

G. Graefe, W. J. McKenna, "The Volcano optimizer generator: extensibility
and efficient search," in *Proceedings of IEEE 9th International
Conference on Data Engineering* (IEEE, 1993), pp. 209–218.
[doi:10.1109/ICDE.1993.344061](https://doi.org/10.1109/ICDE.1993.344061)

Used for: the physical properties that a producer delivers and a
consumer requires, met when the required is at most the delivered, with
a sort as an enforcer placed only where they differ: the guarantee of a
neighbor structure in its type and the requirement of each consumer
(D413, #881, #877).

### Gratl2022

F. A. Gratl, S. Seckler, H.-J. Bungartz, P. Neumann, "N ways to simulate
short-range particle systems: Automated algorithm selection with the
node-level library AutoPas," *Comput. Phys. Commun.* **273**, 108262
(2022).
[doi:10.1016/j.cpc.2021.108262](https://doi.org/10.1016/j.cpc.2021.108262)

Used for: identifying AutoPas, a model for the joint planner.

### GromacsManual2025

M. Abraham, A. Alekseenko, B. Andrews, et al., *GROMACS 2025.4 Manual*
(Zenodo, 2025).
[doi:10.5281/zenodo.17671776](https://doi.org/10.5281/zenodo.17671776)

Used for: the definitions of the `potential-shift`, `potential-switch`
(the fifth-degree switching polynomial), and `force-switch` modifiers,
which the MDIR truncations `shift`, `switch`, and `force_switch` match
and against which the tests check them; the sign convention of the
GROMACS virial; the formats `.top`, `.itp`, and `.gro`; the update groups of
the domain decomposition of GROMACS (Section "Domain decomposition"),
which the disjoint union of the groups of the constraints parallels (D83);
`emtol`, the tolerance of its minimizers on the largest force, which
`[minimize] force_tolerance` parallels (D219); the restraint potential of
bond function 10 (Section "Distance restraints"), flat between `low` and
`up1`, harmonic beyond them, and linear beyond `up2`, which the reader of
topologies takes as the term `restraint_bond` (D477).

### Hairer2003

E. Hairer, C. Lubich, G. Wanner, "Geometric numerical integration
illustrated by the Störmer–Verlet method," *Acta Numer.* **12**, 399–450
(2003).
[doi:10.1017/S0962492902000144](https://doi.org/10.1017/S0962492902000144)

Used for: the properties `symplectic` and `time_reversible` of velocity
Verlet and leapfrog, and why neither conserves energy exactly (B9).

### HamerWu1972

W. J. Hamer, Y.-C. Wu, "Osmotic coefficients and mean activity
coefficients of uni-univalent electrolytes in water at 25 °C," *J. Phys.
Chem. Ref. Data* **1**(4), 1047–1100 (1972).
[doi:10.1063/1.3253108](https://doi.org/10.1063/1.3253108)

Used for: the osmotic coefficient of KCl(aq) at 25 °C (Table 28), the
target of the K–Cl NBFIX fitted in `examples/kcl-osmotic` (#140).

### HansenMcDonald2013

J.-P. Hansen, I. R. McDonald, *Theory of Simple Liquids*, 4th ed.
(Academic Press, Oxford, 2013).
[doi:10.1016/C2010-0-66723-X](https://doi.org/10.1016/C2010-0-66723-X)

Used for: the compressibility sum rule, by which a particle of a
liquid has $\rho\,\tfrac{4\pi}{3}r_c^3 - 1$ neighbors within $r_c$ at a uniform
density, in the estimate of the shift of the correction for the
dispersion (D210).

### Hawkins1996

G. D. Hawkins, C. J. Cramer, D. G. Truhlar, "Parametrized models of
aqueous free energies of solvation based on pairwise descreening of solute
atomic charges from a dielectric medium," *J. Phys. Chem.* **100**,
19824–19839 (1996).
[doi:10.1021/jp961710n](https://doi.org/10.1021/jp961710n)

Used for: the integral of the descreening of a charge by its neighbors in
generalized Born (D143).

### He2024

Y. He, A. Podobas, S. Markidis, "Leveraging MLIR for loop vectorization
and GPU porting of FFT libraries," in *Euro-Par 2023: Parallel Processing
Workshops*, Lecture Notes in Computer Science (Springer, Cham, 2024),
pp. 207–218.
[doi:10.1007/978-3-031-50684-0_16](https://doi.org/10.1007/978-3-031-50684-0_16)

Used for: related work, FFTc, a language for FFTs on dialects of MLIR;
MDIR calls cuFFT and pocketfft for the transforms of PME.

### Henriksen2017

T. Henriksen, N. G. W. Serup, M. Elsman, F. Henglein, C. E. Oancea,
"Futhark: purely functional GPU-programming with nested parallelism and
in-place array updates," in *Proceedings of the 38th ACM SIGPLAN
Conference on Programming Language Design and Implementation (PLDI '17)*
(ACM, 2017), pp. 556–571.
[doi:10.1145/3062341.3062354](https://doi.org/10.1145/3062341.3062354)

Used for: the collection ops of `md_alg` kept as IR between passes, since
fusion and the removal of intermediate buffers need the collection-level
form, and fusion that duplicates computation or reduces parallelism only
where a measurement shows a gain (D408, #866).

### Hess1997

B. Hess, H. Bekker, H. J. C. Berendsen, J. G. E. M. Fraaije, "LINCS: A
linear constraint solver for molecular simulations," *J. Comput. Chem.*
**18**(12), 1463–1472 (1997).
[doi:10.1002/(SICI)1096-987X(199709)18:12<1463::AID-JCC4>3.0.CO;2-H](https://doi.org/10.1002/(SICI)1096-987X(199709)18:12%3C1463::AID-JCC4%3E3.0.CO;2-H)

Used for: the white paper, Section 6.1, which names the constraint
solvers that MDIR does not implement; MDIR has no LINCS.

### Hess2008

B. Hess, C. Kutzner, D. van der Spoel, E. Lindahl, "GROMACS 4:
Algorithms for highly efficient, load-balanced, and scalable molecular
simulation," *J. Chem. Theory Comput.* **4**, 435–447 (2008).
[doi:10.1021/ct700301q](https://doi.org/10.1021/ct700301q)

Used for: eighth-shell domain decomposition with dynamic load balancing
and separate PME ranks, discussed in [prior-art.md](prior-art.md).

### Higham2002

N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed.
(SIAM, Philadelphia, 2002).
[doi:10.1137/1.9780898718027](https://doi.org/10.1137/1.9780898718027)

Used for: the bound of the rounding of a floating-point sum in any order
(Section 4.2), by which a privatized sum agrees with atomics
(D285, white paper Section 8.5).

### HighamMary2019

N. J. Higham and T. Mary, "A New Approach to Probabilistic Rounding Error
Analysis," *SIAM J. Sci. Comput.* **41**, A2815–A2835 (2019).
[doi:10.1137/18M1226312](https://doi.org/10.1137/18M1226312)

Used for: the floor of the bounds of the same-frame fixtures of the rigid
units, from the probabilistic model of the roundings of their sums in f32
(D424, Section 8).

### HillisSteele1986

W. D. Hillis and G. L. Steele Jr., "Data parallel algorithms,"
*Commun. ACM* **29**(12), 1170–1183 (1986).
[doi:10.1145/7902.7903](https://doi.org/10.1145/7902.7903)

Used for: the scan of a warp in log2 rounds, each lane adding the partial
sum of the lane 2^k below it (D296,
[device-primitives.md](device-primitives.md), Section 4).

### HockneyEastwood1988

R. W. Hockney, J. W. Eastwood, *Computer Simulation Using Particles*
(IOP Publishing, Bristol, 1988).
[doi:10.1887/0852743920](https://doi.org/10.1887/0852743920)

Used for: the leapfrog integrator, and the particle–particle
particle–mesh (PPPM) method.

### Hoogerbrugge1992

P. J. Hoogerbrugge, J. M. V. A. Koelman, "Simulating microscopic
hydrodynamic phenomena with dissipative particle dynamics," *Europhys.
Lett.* **19**, 155–160 (1992).
[doi:10.1209/0295-5075/19/3/001](https://doi.org/10.1209/0295-5075/19/3/001)

Used for: dissipative particle dynamics (DPD), the example of a pairwise
thermostat that needs a neighborhood.

### Hoover1985

W. G. Hoover, "Canonical dynamics: Equilibrium phase-space
distributions," *Phys. Rev. A* **31**, 1695–1697 (1985).
[doi:10.1103/PhysRevA.31.1695](https://doi.org/10.1103/PhysRevA.31.1695)

Used for: the Nosé–Hoover equations, the chain of one thermostat (D163a).

### Hub2014

J. S. Hub, B. L. de Groot, H. Grubmüller, G. Groenhof, "Quantifying
artifacts in Ewald simulations of inhomogeneous systems with a net
charge," *J. Chem. Theory Comput.* **10**, 381–390 (2014).
[doi:10.1021/ct400626b](https://doi.org/10.1021/ct400626b)

Used for: the energy of the uniform background that neutralizes a system
with a net charge under Ewald summation, $-\pi Q^2 / (2V\beta^2)$ in units of
$f$ (pme.md).

### Izadi2014

S. Izadi, R. Anandakrishnan, A. V. Onufriev, "Building water models: A
different approach," *J. Phys. Chem. Lett.* **5**, 3863–3871 (2014).
[doi:10.1021/jz501780a](https://doi.org/10.1021/jz501780a)

Used for: OPC, a water model with four sites, whose extra point is a
virtual site (constraints.md, Section 2).

### Jones1924

J. E. Jones, "On the determination of molecular fields. —II. From the
equation of state of a gas," *Proc. R. Soc. Lond. A* **106**, 463–477
(1924).
[doi:10.1098/rspa.1924.0082](https://doi.org/10.1098/rspa.1924.0082)

Used for: the Lennard-Jones potential, the pair term of M0.

### Jorgensen1983

W. L. Jorgensen, J. Chandrasekhar, J. D. Madura, R. W. Impey, M. L. Klein,
"Comparison of simple potential functions for simulating liquid water,"
*J. Chem. Phys.* **79**, 926–935 (1983).
[doi:10.1063/1.445869](https://doi.org/10.1063/1.445869)

Used for: TIP3P, the water model of M1 (D53); also TIP4P, which M1 cannot
run.

### JoungCheatham2008

I. S. Joung, T. E. Cheatham III, "Determination of alkali and halide
monovalent ion parameters for use in explicitly solvated biomolecular
simulations," *J. Phys. Chem. B* **112**(30), 9020–9041 (2008).
[doi:10.1021/jp8001614](https://doi.org/10.1021/jp8001614)

Used for: the ions K⁺ and Cl⁻ for TIP3P (`frcmod.ionsjc_tip3p` of
AmberTools) of `examples/kcl-osmotic`, whose K–Cl pair is refitted there
(#140).

### Jung2018

J. Jung, C. Kobayashi, Y. Sugita, "Kinetic energy definition in velocity
Verlet integration for accurate pressure evaluation," *J. Chem. Phys.*
**148**, 164109 (2018).
[doi:10.1063/1.5008438](https://doi.org/10.1063/1.5008438)

Used for: the kinetic energy from the half steps, which the pressure
takes (D45).

### Jung2019

J. Jung, C. Kobayashi, Y. Sugita, "Optimal temperature evaluation in
molecular dynamics simulations with a large time step," *J. Chem. Theory
Comput.* **15**, 84–94 (2019).
[doi:10.1021/acs.jctc.8b00874](https://doi.org/10.1021/acs.jctc.8b00874)

Used for: the optimal temperature, from the kinetic energies at the step
and at the half steps, which the log reports and the thermostats control,
with the half steps measured under constraints (D45,
D203, D263).

### Jung2020

J. Jung, Y. Sugita, "Group-based evaluation of temperature and pressure
for molecular dynamics simulation with a large time step," *J. Chem.
Phys.* **153**, 234115 (2020).
[doi:10.1063/5.0027873](https://doi.org/10.1063/5.0027873)

Used for: the pressure of the groups that the barostat scales, the
waters of SETTLE and the clusters of SHAKE by their centers, with the
kinetic energy of the centers at the half steps from their forces alone
(its eqs. 32–42), which the barostat and the log take
(D264); its density of water and area per lipid
against the time step as the yardsticks of #268.

### Jung2026

J. Jung, D. Ugarte La Torre, C. Kobayashi, K. Ozaki, Y. Sugita,
"Optimized M-SHAKE constraint implementations for GPU-accelerated
molecular dynamics: Balancing precision and performance across
architectures," *J. Comput. Chem.* **47**(25), e70492 (2026).
[doi:10.1002/jcc.70492](https://doi.org/10.1002/jcc.70492)

Used for: the error of the velocities that the rounding of a constraint
in single precision makes, the change of a step divided by the step, as
the source of the drift of the energy, and M-SHAKE for the waters in
mixed precision, whose change is a small number (D112).

### Kelley2025

B. Kelley, S. Rajamanickam, "LAPIS: A performance portable, high
productivity compiler framework," arXiv:2509.25605 (2025).
[doi:10.48550/arXiv.2509.25605](https://doi.org/10.48550/arXiv.2509.25605)

Used for: related work, a compiler on MLIR for sparse and dense linear
algebra that emits Kokkos.

### Khrabrov2024

K. Khrabrov, A. Ber, A. Tsypin, et al., "$\nabla^2$DFT: A universal quantum
chemistry dataset of drug-like molecules and a benchmark for neural network
potentials," *Advances in Neural Information Processing Systems* **37**,
Datasets and Benchmarks Track (2024); arXiv:2406.14347.
[doi:10.48550/arXiv.2406.14347](https://doi.org/10.48550/arXiv.2406.14347)

Used for: the pretrained PaiNN of ML4's baselines, the benchmark's
checkpoint of the split `train_large` (docs/ml4-baselines.md).

### Kirkwood1935

J. G. Kirkwood, "Statistical mechanics of fluid mixtures," *J. Chem.
Phys.* **3**(5), 300–313 (1935).
[doi:10.1063/1.1749657](https://doi.org/10.1063/1.1749657)

Used for: thermodynamic integration, dF/dλ = ⟨∂H/∂λ⟩ (D161).

### Knuth1998

D. E. Knuth, *The Art of Computer Programming*, Vol. 3, *Sorting and
Searching*, 2nd ed. (Addison-Wesley, Reading, Massachusetts, 1998),
ISBN 0-201-89685-0. No DOI; checked on 2026-10-18 against the author's
page of the volume (www-cs-faculty.stanford.edu/~knuth/taocp.html).

Used for: Section 6.4, hashing: the multiplicative hash and the search
of the next slots in turn (linear probing) of the table of the particles
of a block, in which the kernel of the tuples evaluated once adds the
values of a block before it adds them to the destinations
(D283).

### KolafaPerram1992

J. Kolafa, J. W. Perram, "Cutoff errors in the Ewald summation formulae
for point charge systems," *Mol. Simul.* **9**, 351–368 (1992).
[doi:10.1080/08927029208049126](https://doi.org/10.1080/08927029208049126)

Used for: the rms force error of the real-space sum of Ewald at its
cutoff, $2\sum_i q_i^2\,e^{-\beta^2r_c^2}/\sqrt{N r_c V}$, which `mdir check`
evaluates for `coulomb_cutoff` (pme.md, Section 4; D[coulomb-cutoff]).

### Kovacs2025

D. P. Kovács, J. H. Moore, N. J. Browning, et al., "MACE-OFF: Short-range
transferable machine learning force fields for organic molecules," *J. Am.
Chem. Soc.* **147**, 17598–17611 (2025).
[doi:10.1021/jacs.4c07099](https://doi.org/10.1021/jacs.4c07099)

Used for: MACE-OFF23, the MACE of ML4's baselines, trained on SPICE with
water (docs/ml4-baselines.md).

### Krautler2001

V. Kräutler, W. F. van Gunsteren, P. H. Hünenberger, "A fast SHAKE
algorithm to solve distance constraint equations for small molecules in
molecular dynamics simulations," *J. Comput. Chem.* **22**(5), 501–508
(2001).
[doi:10.1002/1096-987X(20010415)22:5<501::AID-JCC1021>3.0.CO;2-V](https://doi.org/10.1002/1096-987X(20010415)22:5%3C501::AID-JCC1021%3E3.0.CO;2-V)

Used for: M-SHAKE, the iterations of Newton on all the bonds of a group
at once: the groups of SHAKE, and the rigid waters below double
precision (D112).

### Laio2002

A. Laio, M. Parrinello, "Escaping free-energy minima," *Proc. Natl. Acad.
Sci. USA* **99**, 12562–12566 (2002).
[doi:10.1073/pnas.202427399](https://doi.org/10.1073/pnas.202427399)

Used for: metadynamics, the example of a history-dependent bias in the
design review.

### Lattner2021

C. Lattner, M. Amini, U. Bondhugula, et al., "MLIR: Scaling compiler
infrastructure for domain specific computation," in *2021 IEEE/ACM
International Symposium on Code Generation and Optimization (CGO)*
(IEEE, 2021), pp. 2–14.
[doi:10.1109/CGO51591.2021.9370308](https://doi.org/10.1109/CGO51591.2021.9370308)

Used for: MLIR, the compiler infrastructure that MDIR is built on.

### LeGrand2013

S. Le Grand, A. W. Götz, R. C. Walker, "SPFP: Speed without
compromise—A mixed precision model for GPU accelerated molecular dynamics
simulations," *Comput. Phys. Commun.* **184**, 374–380 (2013).
[doi:10.1016/j.cpc.2012.09.022](https://doi.org/10.1016/j.cpc.2012.09.022)

Used for: accumulation in fixed point with integer atomic additions,
whose result does not depend on the order of the threads.

### Leimkuhler2013

B. Leimkuhler, C. Matthews, "Rational construction of stochastic numerical
methods for molecular sampling," *Appl. Math. Res. Express* **2013**(1), 34
(2013).
[doi:10.1093/amrx/abs010](https://doi.org/10.1093/amrx/abs010)

Used for: the splitting BAOAB of Langevin dynamics, whose positions sample
the canonical distribution to second order in the step (F1).

### Leimkuhler2016

B. Leimkuhler, C. Matthews, "Efficient molecular dynamics using geodesic
integration and solvent–solute splitting," *Proc. R. Soc. A* **472**,
20160138 (2016).
[doi:10.1098/rspa.2016.0138](https://doi.org/10.1098/rspa.2016.0138)

Used for: BAOAB with holonomic constraints, the projection of the
velocities after each part of the step (F1): g-BAOAB, the step of Langevin
dynamics with constraints, from its Appendix with one drift in each A
(D265).

### Lekien2005

F. Lekien, J. Marsden, "Tricubic interpolation in three dimensions,"
*Int. J. Numer. Methods Eng.* **63**, 455–471 (2005).
[doi:10.1002/nme.1296](https://doi.org/10.1002/nme.1296)

Used for: the tricubic patch of a tabulated function of three arguments,
which matches the values, the first derivatives, and the mixed ones at the
corners of its cell (D165).

### Li2014

P. Li, K. M. Merz, "Taking into account the ion-induced dipole
interaction in the nonbonded model of ions," *J. Chem. Theory Comput.*
**10**, 289–297 (2014).
[doi:10.1021/ct400751u](https://doi.org/10.1021/ct400751u)

Used for: the 12-6-4 model of ions, which the readers of M1 reject.

### Liang2026

J. Liang, L. Lu, A. Barnett, L. Greengard, S. Jiang, "Accelerating
molecular dynamics simulations using fast Ewald summation with prolates,"
*Nat. Commun.* **17**, 6681 (2026).
[doi:10.1038/s41467-026-73232-8](https://doi.org/10.1038/s41467-026-73232-8)

Used for: Ewald summation with prolates (ESP), the prolate spheroidal wave
function of order zero as the splitting and the spreading kernel of
particle mesh Ewald, its parameters from a tolerance (Table 2), and the
relative force error of eq. 16 (issue #334, D266). Its code
(doi:10.5281/zenodo.19547608) served as an oracle of normalizations only.

### Lindgren2024

E. Lindgren, M. Rahm, E. Fransson, et al., "calorine: A Python package
for constructing and sampling neuroevolution potential models," *J. Open
Source Softw.* **9**, 6264 (2024).
[doi:10.21105/joss.06264](https://doi.org/10.21105/joss.06264)

Used for: calorine, whose evaluator of NEP models on the CPU is an oracle
of MDIR's NEP term ([nep.md](nep.md), Section 8, D356).

### Lingenheil2008

M. Lingenheil, R. Denschlag, R. Reichold, P. Tavan, "The
"hot-solvent/cold-solute" problem revisited," *J. Chem. Theory Comput.*
**4**, 1293–1306 (2008).
[doi:10.1021/ct8000365](https://doi.org/10.1021/ct8000365)

Used for: the check that the solute and the solvent of a thermostatted
run share one temperature (D203).

### Loche2025

P. Loche, K. K. Huguenin-Dumittan, M. Honarmand, Q. Xu, E. Rumiantsev,
W. B. How, M. F. Langer, M. Ceriotti, "Fast and flexible long-range models
for atomistic machine learning," *J. Chem. Phys.* **162**, 142501 (2025).
[doi:10.1063/5.0251713](https://doi.org/10.1063/5.0251713)

Used for: torch-pme, the independent differentiable particle mesh Ewald
that the derivative of the energy in the charges is checked against
(D231).

### Lorentz1881

H. A. Lorentz, "Ueber die Anwendung des Satzes vom Virial in der
kinetischen Theorie der Gase," *Ann. Phys.* **248**, 127–136 (1881).
[doi:10.1002/andp.18812480110](https://doi.org/10.1002/andp.18812480110)

Used for: the arithmetic mean of the size parameter in the
Lorentz–Berthelot mixing rule.

### Louwerse2006

M. J. Louwerse, E. J. Baerends, "Calculation of pressure in case of
periodic boundary conditions," *Chem. Phys. Lett.* **421**, 138–141
(2006).
[doi:10.1016/j.cplett.2006.01.087](https://doi.org/10.1016/j.cplett.2006.01.087)

Used for: the virial of pair forces with minimum-image displacements
under periodic boundaries, from which the pressure follows (B8).

### Lyubartsev1992

A. P. Lyubartsev, A. A. Martsinovski, S. V. Shevkunov,
P. N. Vorontsov-Velyaminov, "New approach to Monte Carlo calculation of
the free energy: Method of expanded ensembles," *J. Chem. Phys.* **96**,
1776–1783 (1992).
[doi:10.1063/1.462133](https://doi.org/10.1063/1.462133)

Used for: expanded ensembles, a protocol of `ensemble`.

### MacKerell2004

A. D. MacKerell, M. Feig, C. L. Brooks, "Extending the treatment of
backbone energetics in protein force fields: Limitations of gas-phase
quantum mechanics in reproducing protein conformational distributions in
molecular dynamics simulations," *J. Comput. Chem.* **25**, 1400–1415
(2004).
[doi:10.1002/jcc.20065](https://doi.org/10.1002/jcc.20065)

Used for: CMAP, the correction map of two backbone dihedrals, a bicubic
patch in each cell of a grid (tuples.md, Section 6).

### LuoRoux2010

Y. Luo, B. Roux, "Simulation of osmotic pressure in concentrated aqueous
salt solutions," *J. Phys. Chem. Lett.* **1**, 183–189 (2010).
[doi:10.1021/jz900079w](https://doi.org/10.1021/jz900079w)

Used for: the osmotic pressure read from the force on walls that act on
the ions only, the example of `observe` (D189).

### Maier2015

J. A. Maier, C. Martinez, K. Kasavajhala, L. Wickstrom, K. E. Hauser,
C. Simmerling, "ff14SB: Improving the accuracy of protein side chain and
backbone parameters from ff99SB," *J. Chem. Theory Comput.* **11**,
3696–3713 (2015).
[doi:10.1021/acs.jctc.5b00255](https://doi.org/10.1021/acs.jctc.5b00255)

Used for: ff14SB, the protein force field of M1 (D53).

### Marrink2007

S. J. Marrink, H. J. Risselada, S. Yefimov, D. P. Tieleman, A. H. de Vries,
"The MARTINI force field: Coarse grained model for biomolecular
simulations," *J. Phys. Chem. B* **111**, 7812–7824 (2007).
[doi:10.1021/jp071097f](https://doi.org/10.1021/jp071097f)

Used for: the Martini 2 force field, including its lipids, deferred
(D53).

### Martinez2009

L. Martínez, R. Andrade, E. G. Birgin, J. M. Martínez, "PACKMOL: A package
for building initial configurations for molecular dynamics simulations,"
*J. Comput. Chem.* **30**, 2157–2164 (2009).
[doi:10.1002/jcc.21224](https://doi.org/10.1002/jcc.21224)

Used for: packing the POPC bilayer of the comparison of D119, whose close
contacts led to D120.

### Marsaglia2000

G. Marsaglia, W. W. Tsang, "A simple method for generating gamma
variables," *ACM Trans. Math. Softw.* **26**, 363–372 (2000).
[doi:10.1145/358407.358414](https://doi.org/10.1145/358407.358414)

Used for: the sum of the squares of normal deviates that the thermostat
takes, drawn as a gamma deviate (`runtime/mdrt.c`).

### Martyna1992

G. J. Martyna, M. L. Klein, M. Tuckerman, "Nosé–Hoover chains: The
canonical ensemble via continuous dynamics," *J. Chem. Phys.* **97**,
2635–2643 (1992).
[doi:10.1063/1.463940](https://doi.org/10.1063/1.463940)

Used for: the Nosé–Hoover chain, its conserved energy and the masses of
its thermostats, `method = "NOSE-HOOVER"` (D163a).

### Martyna1996

G. J. Martyna, M. E. Tuckerman, D. J. Tobias, M. L. Klein, "Explicit
reversible integrators for extended systems dynamics," *Mol. Phys.*
**87**, 1117–1157 (1996).
[doi:10.1080/00268979600100761](https://doi.org/10.1080/00268979600100761)

Used for: the factorization of the action of a Nosé–Hoover chain by the
Suzuki–Yoshida weights (D163a).

### McGibbon2015

R. T. McGibbon, K. A. Beauchamp, M. P. Harrigan, et al., "MDTraj: A modern
open library for the analysis of molecular dynamics trajectories,"
*Biophys. J.* **109**, 1528–1532 (2015).
[doi:10.1016/j.bpj.2015.08.015](https://doi.org/10.1016/j.bpj.2015.08.015)

Used for: MDTraj, one of the programs of analysis compared in the roadmap
(Section 8).

### Merz2018

P. T. Merz, M. R. Shirts, "Testing for physical validity in molecular
simulations," *PLOS ONE* **13**, e0202764 (2018).
[doi:10.1371/journal.pone.0202764](https://doi.org/10.1371/journal.pone.0202764)

Used for: the tests of physical validity that the roadmap plans for the
mixed precision and the couplings: the convergence of the fluctuation of
the energy with the step, the distribution of the kinetic energy and its
equipartition, and the ensemble tests at two states, which that paper
applies to isotropic coupling only.

### Metropolis1953

N. Metropolis, A. W. Rosenbluth, M. N. Rosenbluth, A. H. Teller,
E. Teller, "Equation of state calculations by fast computing machines,"
*J. Chem. Phys.* **21**, 1087–1092 (1953).
[doi:10.1063/1.1699114](https://doi.org/10.1063/1.1699114)

Used for: the Metropolis acceptance test (`dyn.metropolis`).

### MichaudAgrawal2011

N. Michaud-Agrawal, E. J. Denning, T. B. Woolf, O. Beckstein, "MDAnalysis: A
toolkit for the analysis of molecular dynamics simulations," *J. Comput.
Chem.* **32**, 2319–2327 (2011).
[doi:10.1002/jcc.21787](https://doi.org/10.1002/jcc.21787)

Used for: MDAnalysis, one of the programs of analysis compared in the
roadmap (Section 8).

### Miyamoto1992

S. Miyamoto, P. A. Kollman, "Settle: An analytical version of the SHAKE
and RATTLE algorithm for rigid water models," *J. Comput. Chem.* **13**,
952–962 (1992).
[doi:10.1002/jcc.540130805](https://doi.org/10.1002/jcc.540130805)

Used for: SETTLE, the constraints of rigid water in double precision
(M1; below it, M-SHAKE, D112).

### Mohr2025

P. J. Mohr, D. B. Newell, B. N. Taylor, E. Tiesinga, "CODATA recommended
values of the fundamental physical constants: 2022," *Rev. Mod. Phys.*
**97**, 025002 (2025).
[doi:10.1103/RevModPhys.97.025002](https://doi.org/10.1103/RevModPhys.97.025002)

Used for: the nominal vacuum permittivity and its uncertainty; together
with the SI defining constants it determines the Coulomb coefficient.

### Molinero2009

V. Molinero, E. B. Moore, "Water modeled as an intermediate element
between carbon and silicon," *J. Phys. Chem. B* **113**, 4008–4016 (2009).
[doi:10.1021/jp805227c](https://doi.org/10.1021/jp805227c)

Used for: the mW water, the Stillinger-Weber form with the parameters of
water, whose two-body term has a pole at its cutoff (D159) and whose
three-body term is a term over triplets (D160).

### Moses2020

W. S. Moses, V. Churavy, "Instead of rewriting foreign code for machine
learning, automatically synthesize fast gradients," in *Advances in
Neural Information Processing Systems 33 (NeurIPS 2020)* (Curran
Associates, 2020), pp. 12472–12485. No DOI;
[proceedings page](https://proceedings.neurips.cc/paper_files/paper/2020/hash/9332c513ef44b682e9347822c2e457ac-Abstract.html).

Used for: Enzyme, automatic differentiation at the level of LLVM, which
is not the default path of MDIR (D2).

### Mudalige2012

G. R. Mudalige, M. B. Giles, I. Reguly, C. Bertolli, P. H. J. Kelly,
"OP2: An active library framework for solving unstructured mesh-based
applications on multi-core and many-core architectures," in *2012
Innovative Parallel Computing (InPar)* (IEEE, 2012), pp. 1–12.
[doi:10.1109/InPar.2012.6339594](https://doi.org/10.1109/InPar.2012.6339594)

Used for: OP2, the origin of loops with access descriptors.

### Musaelian2023

A. Musaelian, S. Batzner, A. Johansson, et al., "Learning local
equivariant representations for large-scale atomistic dynamics," *Nat.
Commun.* **14**, 579 (2023).
[doi:10.1038/s41467-023-36329-y](https://doi.org/10.1038/s41467-023-36329-y)

Used for: Allegro, the example of a strictly local learned potential, and
the model of ML1 (docs/metatomic-ml1.md), which the `nequip` package's ASE
calculator evaluates as its reference.

### Neumann2004

T. Neumann, G. Moerkotte, "A combined framework for grouping and order
optimization," in *Proceedings 2004 VLDB Conference* (Elsevier, 2004),
pp. 960–971.
[doi:10.1016/B978-012088469-8.50084-X](https://doi.org/10.1016/B978-012088469-8.50084-X)

Used for: grouping as a property apart from ordering, and weaker: the
organization axis of the layout contract of a neighbor structure, where
`grouped_by` is below `stable` (D413, #881).

### Nose1984

S. Nosé, "A molecular dynamics method for simulations in the canonical
ensemble," *Mol. Phys.* **52**, 255–268 (1984).
[doi:10.1080/00268978400101201](https://doi.org/10.1080/00268978400101201)

Used for: the extended system of a thermostat (D163a).

### NocedalWright2006

J. Nocedal, S. J. Wright, *Numerical Optimization*, 2nd ed., Springer
Series in Operations Research and Financial Engineering (Springer, New
York, 2006).
[doi:10.1007/978-0-387-40065-5](https://doi.org/10.1007/978-0-387-40065-5)

Used for: the first-order condition of a minimum under equality
constraints, on which the force tolerance of a minimization rests
(D219).

### Onufriev2004

A. Onufriev, D. Bashford, D. A. Case, "Exploring protein native states and
large-scale conformational changes with a modified generalized Born
model," *Proteins* **55**, 383–394 (2004).
[doi:10.1002/prot.20033](https://doi.org/10.1002/prot.20033)

Used for: the Born radii of OBC from the integral of the descreening, and
its parameters α, β, γ (D143).

### Osipov2013

A. Osipov, V. Rokhlin, H. Xiao, *Prolate Spheroidal Wave Functions of
Order Zero*, Applied Mathematical Sciences **187** (Springer, New York,
2013).
[doi:10.1007/978-1-4614-8259-8](https://doi.org/10.1007/978-1-4614-8259-8)

Used for: the properties of $\psi_0^c$ that ESP rests on, its eigenvalue
and its expansion in Legendre polynomials (issue #334, D266).

### Pall2013

S. Páll, B. Hess, "A flexible algorithm for calculating pair interactions
on SIMD architectures," *Comput. Phys. Commun.* **184**, 2641–2650
(2013).
[doi:10.1016/j.cpc.2013.06.003](https://doi.org/10.1016/j.cpc.2013.06.003)

Used for: cluster pair lists (clusters of a fixed number of particles,
lists of cluster pairs searched by bounding boxes, masks of interactions
and exclusions), discussed in [prior-art.md](prior-art.md); the tile
structure of MDIR (D82) follows them, see
[neighbor-tiles.md](neighbor-tiles.md), and the groups of 16 (D89) share
their aim, see [neighbor-groups.md](neighbor-groups.md).

### Pall2020

S. Páll, A. Zhmurov, P. Bauer, et al., "Heterogeneous parallelization
and acceleration of molecular dynamics simulations in GROMACS," *J. Chem.
Phys.* **153**, 134110 (2020).
[doi:10.1063/5.0018516](https://doi.org/10.1063/5.0018516)

Used for: the dual pair list with dynamic (rolling) pruning, the pruning
of cluster pairs on the GPU, and the fixed lifetime of the pair list with
a buffer estimated from a tolerance of the energy drift, which the tile
structure of MDIR (D82) follows or departs from; see
[neighbor-tiles.md](neighbor-tiles.md). The dual list of the groups (D114)
has the purpose of the dynamic pruning, with an exact test in place of the
estimate (white paper, Section 4.5).

### Park2024

Y. Park, J. Kim, S. Hwang, S. Han, "Scalable parallel algorithm for graph
neural network interatomic potentials in molecular dynamics
simulations," *J. Chem. Theory Comput.* **20**, 4857–4868 (2024).
[doi:10.1021/acs.jctc.4c00190](https://doi.org/10.1021/acs.jctc.4c00190)

Used for: SevenNet, the example of a message-passing learned potential
with per-layer communication.

### Peng2025

M. J. Peng, W. S. Moses, O. Zinenko, C. Dubach, "Sound and modular
activity analysis for automatic differentiation in MLIR," *Proc. ACM
Program. Lang.* **9**(OOPSLA2), 2087–2114 (2025).
[doi:10.1145/3763125](https://doi.org/10.1145/3763125)

Used for: related work, an activity analysis for automatic
differentiation on MLIR, proved sound as an abstract interpretation.

### Piessens1983

R. Piessens, E. de Doncker-Kapenga, C. W. Überhuber, D. K. Kahaner,
*QUADPACK: A Subroutine Package for Automatic Integration*, Springer Series
in Computational Mathematics **1** (Springer, Berlin, 1983).
[doi:10.1007/978-3-642-61786-7](https://doi.org/10.1007/978-3-642-61786-7)

Used for: the adaptive Gauss–Kronrod quadrature of 7 and 15 points that
integrates the tail of a pair term beyond the cutoff in the correction for
the dispersion (D209).

### Plimpton1995

S. Plimpton, "Fast parallel algorithms for short-range molecular
dynamics," *J. Comput. Phys.* **117**, 1–19 (1995).
[doi:10.1006/jcph.1995.1039](https://doi.org/10.1006/jcph.1995.1039)

Used for: the spatial decomposition of a periodic cell into domains, with
ghost copies of the particles near each domain, and the choice between
computing each pair at both owners and computing it once with the force
on the ghost returned to its owner (D275,
[distributed-ml2.md](distributed-ml2.md)).

### Predescu2020

C. Predescu, A. K. Lerer, R. A. Lippert, et al., “The u-series: A separable
decomposition for electrostatics computation with improved accuracy,”
*J. Chem. Phys.* **152**, 084113 (2020).
[doi:10.1063/1.5129393](https://doi.org/10.1063/1.5129393)

### Press2007

W. H. Press, S. A. Teukolsky, W. T. Vetterling, B. P. Flannery,
*Numerical Recipes: The Art of Scientific Computing*, 3rd ed. (Cambridge
University Press, Cambridge, 2007), Section 3.6.

Used for: the bicubic patch of a tabulated function of two arguments from
the values and the derivatives at the corners of its cell (D165).

### PTXISA

NVIDIA, *Parallel Thread Execution ISA*, version 9.5, Section 9.7.3.15,
"Floating Point Instructions: sqrt" (the maximum relative error of
`sqrt.approx.f32`, $2^{-23}$). No paper;
[docs.nvidia.com/cuda/parallel-thread-execution](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#floating-point-instructions-sqrt)
(read 2026-12-16).

Used for: the error of the binary32 square root of the kernels, which
libdevice's `__nv_sqrtf` lowers to without `__CUDA_PREC_SQRT`, in the
noise of D484.

### Quentrec1973

B. Quentrec, C. Brot, "New method for searching for neighbors in
molecular dynamics computations," *J. Comput. Phys.* **13**, 430–432
(1973).
[doi:10.1016/0021-9991(73)90046-6](https://doi.org/10.1016/0021-9991(73)90046-6)

Used for: binning particles into cells to search for neighbors (cell
lists), the first stage of every neighbor build.

### Rathgeber2012

F. Rathgeber, G. R. Markall, L. Mitchell, et al., "PyOP2: A high-level
framework for performance-portable simulations on unstructured meshes,"
in *2012 SC Companion: High Performance Computing, Networking Storage and
Analysis* (IEEE, 2012), pp. 1116–1123.
[doi:10.1109/SC.Companion.2012.134](https://doi.org/10.1109/SC.Companion.2012.134)

Used for: PyOP2, with OP2 the origin of loops with access descriptors.

### ReactantJl

EnzymeAD, "Reactant.jl," a compiler of Julia functions to MLIR, with
automatic differentiation by EnzymeMLIR and executables for CPUs, GPUs,
and TPUs through XLA, under the MIT license. No paper;
[github.com/EnzymeAD/Reactant.jl](https://github.com/EnzymeAD/Reactant.jl)
(read 2026-10-02).

Used for: related work, a compiler on MLIR with differentiation at the
level of MLIR.

### Reinecke2019

M. Reinecke, "pocketfft," a library of fast Fourier transforms in C,
Max-Planck-Society (2010–2019), under the 3-clause BSD license.
[gitlab.mpcdf.mpg.de/mtr/pocketfft](https://gitlab.mpcdf.mpg.de/mtr/pocketfft)

Used for: the FFT of particle mesh Ewald on the host (D64, pme.md).

### Rinard1997

M. C. Rinard, P. C. Diniz, "Commutativity analysis: a new analysis
technique for parallelizing compilers," *ACM Transactions on Programming
Languages and Systems* **19**, 942–991 (1997).
[doi:10.1145/267959.269969](https://doi.org/10.1145/267959.269969)

Used for: why a consumer's requirement is declared and checked, not
inferred from its code: an inference from code is the conservative guess
that the declaration replaces (D415, #877).

### Roe2013

D. R. Roe, T. E. Cheatham III, "PTRAJ and CPPTRAJ: Software for processing
and analysis of molecular dynamics trajectory data," *J. Chem. Theory
Comput.* **9**, 3084–3095 (2013).
[doi:10.1021/ct400341p](https://doi.org/10.1021/ct400341p)

Used for: cpptraj, the program of analysis of the comparisons of
`scripts/benchmarks/mdbench/structure.py`, and one of those compared in the
roadmap (Section 8).

### Ryckaert1977

J.-P. Ryckaert, G. Ciccotti, H. J. C. Berendsen, "Numerical integration
of the cartesian equations of motion of a system with constraints:
molecular dynamics of n-alkanes," *J. Comput. Phys.* **23**, 327–341
(1977).
[doi:10.1016/0021-9991(77)90098-5](https://doi.org/10.1016/0021-9991(77)90098-5)

Used for: SHAKE, the constraints of the bonds of hydrogen (M1).

### Saad2003

Y. Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed. (SIAM,
Philadelphia, 2003).
[doi:10.1137/1.9780898718003](https://doi.org/10.1137/1.9780898718003)

Used for: the compressed sparse row form (CSR) of a sparse matrix, among
the storage schemes of Chapter 3: the ragged rows of a relation, the incidence structure of the tuples
in them (D314, `include/mdir/Conversion/RaggedRows.h`).

### Salmon2011

J. K. Salmon, M. A. Moraes, R. O. Dror, D. E. Shaw, "Parallel random
numbers: As easy as 1, 2, 3," in *Proceedings of 2011 International
Conference for High Performance Computing, Networking, Storage and
Analysis (SC '11)* (ACM, 2011), pp. 1–12.
[doi:10.1145/2063384.2063405](https://doi.org/10.1145/2063384.2063405)

Used for: counter-based random numbers (Random123) and the Philox
generator, Philox 4×32 with 10 rounds in M1 (`runtime/mdrt.c`), checked
against the known answers of Random123 (`test/Runtime/random.test`).

### SalomonFerrer2013

R. Salomon-Ferrer, A. W. Götz, D. Poole, S. Le Grand, R. C. Walker,
"Routine microsecond molecular dynamics simulations with AMBER on GPUs.
2. Explicit solvent particle mesh Ewald," *J. Chem. Theory Comput.* **9**,
3878–3888 (2013).
[doi:10.1021/ct400314y](https://doi.org/10.1021/ct400314y)

Used for: the layout of a neighbor list on a GPU published in Section
3.3: groups of particles that share the list of the particles within the
extended cutoff of any of them, each pair once, walked a warp at a time
with the exclusions masked. The groups of 16 of MDIR (D89) take this
layout, with an order, a search, and a test of validity of their own
([neighbor-groups.md](neighbor-groups.md)); compared with in
`scripts/experiments/neighbor-structures` (2026-10-01).

### Saunders2018

W. R. Saunders, J. Grant, E. H. Müller, "A domain specific language for
performance portable molecular dynamics algorithms," *Comput. Phys.
Commun.* **224**, 119–135 (2018).
[doi:10.1016/j.cpc.2017.11.006](https://doi.org/10.1016/j.cpc.2017.11.006)

Used for: PPMD, the origin of the particle and pair loops of `md_exec`
(P11 to P18); see [prior-art.md](prior-art.md).

### Schoenholz2020

S. S. Schoenholz, E. D. Cubuk, "JAX MD: A framework for differentiable
physics," in *Advances in Neural Information Processing Systems 33
(NeurIPS 2020)* (Curran Associates, 2020), pp. 11428–11441. No DOI;
[proceedings page](https://proceedings.neurips.cc/paper_files/paper/2020/hash/83d3d4b6c9579515e1679aca8cbc8033-Abstract.html).

Used for: identifying JAX-MD, a system discussed in
[prior-art.md](prior-art.md).

### SchottVerdugo2019

S. Schott-Verdugo, H. Gohlke, "PACKMOL-Memgen: A simple-to-use,
generalized workflow for membrane-protein–lipid-bilayer system building,"
*J. Chem. Inf. Model.* **59**, 2522–2528 (2019).
[doi:10.1021/acs.jcim.9b00269](https://doi.org/10.1021/acs.jcim.9b00269)

Used for: the input of PACKMOL for the POPC bilayer of D119.

### Schutt2021

K. T. Schütt, O. T. Unke, M. Gastegger, "Equivariant message passing for
the prediction of tensorial properties and molecular spectra," in
*Proceedings of the 38th International Conference on Machine Learning*,
PMLR **139**, 9377–9388 (2021); arXiv:2102.03150.
[doi:10.48550/arXiv.2102.03150](https://doi.org/10.48550/arXiv.2102.03150)

Used for: PaiNN, the architecture of ML4's first baseline, as SchNetPack 2
implements it (docs/ml4-baselines.md).

### Shaw2005

D. E. Shaw, "A fast, scalable method for the parallel evaluation of
distance-limited pairwise particle interactions," *J. Comput. Chem.*
**26**, 1318–1328 (2005).
[doi:10.1002/jcc.20267](https://doi.org/10.1002/jcc.20267)

Used for: the Neutral Territory tower and half plate (D428).

### Shih2021

Y.-H. Shih, G. Wright, J. Andén, J. Blaschke, A. H. Barnett, "cuFINUFFT: a
load-balanced GPU library for general-purpose nonuniform FFTs," in *2021
IEEE International Parallel and Distributed Processing Symposium Workshops
(IPDPSW)*, 688–697 (2021).
[doi:10.1109/IPDPSW52791.2021.00105](https://doi.org/10.1109/IPDPSW52791.2021.00105)

Used for: the binning of the particles by the points they spread to and
the spreading into blocks of the grid in shared memory: the prototype of
issue #334 (D266), and the spreading into tiles of PME on a device, of
the B-splines and of the prolate kernel (D282, issue #336,
[pme.md](pme.md#33-spreading-through-tiles)).

### Shirts2007

M. R. Shirts, D. L. Mobley, J. D. Chodera, V. S. Pande, "Accurate and
efficient corrections for missing dispersion interactions in molecular
simulations," *J. Phys. Chem. B* **111**, 13052–13063 (2007).
[doi:10.1021/jp0735987](https://doi.org/10.1021/jp0735987)

Used for: the correction for the dispersion beyond the cutoff, to the
energy and the pressure (M1).

### Shirts2013

M. R. Shirts, "Simple quantitative tests to validate sampling from
thermodynamic ensembles," *J. Chem. Theory Comput.* **9**(2), 909–926
(2013).
[doi:10.1021/ct300688p](https://doi.org/10.1021/ct300688p)

Used for: the tests of the ensembles of the thermostat and the barostat,
from the ratio of the distributions of two runs at different temperatures
or pressures (`scripts/validation/ensembles`).

### ShirtsChodera2008

M. R. Shirts, J. D. Chodera, "Statistically optimal analysis of samples
from multiple equilibrium states," *J. Chem. Phys.* **129**(12), 124105
(2008).
[doi:10.1063/1.2978177](https://doi.org/10.1063/1.2978177)

Used for: MBAR, the estimator of `scripts/free-energy.py`, and the energies of every state that [free_energy] writes for it (D161).

### Slattery2022

S. Slattery, S. T. Reeve, C. Junghans, et al., "Cabana: A performance
portable library for particle-based simulations," *J. Open Source Softw.*
**7**(72), 4115 (2022).
[doi:10.21105/joss.04115](https://doi.org/10.21105/joss.04115)

Used for: identifying Cabana, a model for the runtime; full and half
neighbor lists and their layout as parameters of the list's type, the
closest precedent in particle codes of the traversal and the
organization in `!mdrt.neighbors` (D413, #881).

### Slepian1961

D. Slepian, H. O. Pollak, "Prolate spheroidal wave functions, Fourier
analysis and uncertainty — I," *Bell Syst. Tech. J.* **40**, 43–63
(1961).
[doi:10.1002/j.1538-7305.1961.tb03976.x](https://doi.org/10.1002/j.1538-7305.1961.tb03976.x)

Used for: the prolate spheroidal wave functions as the functions of a
given band limit most concentrated on an interval, the property that ESP
uses (issue #334, D266).

### SohnelNovotny1985

O. Söhnel, P. Novotný, *Densities of Aqueous Solutions of Inorganic
Substances*, Physical Sciences Data **22** (Elsevier, Amsterdam, 1985),
ISBN 0-444-99596-X. No DOI.

Used for: the source of the densities of [CRCHandbook](#crchandbook),
through which `examples/kcl-osmotic` relates the molality and the
molarity of KCl(aq) (#140).

### Song2024

K. Song, R. Zhao, J. Liu, et al., "General-purpose machine-learned
potential for 16 elemental metals and their alloys," *Nat. Commun.* **15**,
10208 (2024).
[doi:10.1038/s41467-024-54554-x](https://doi.org/10.1038/s41467-024-54554-x)

Used for: NEP4, the version of NEP that MDIR reads, and its model of 16
metals, a reference model of the validation ([nep.md](nep.md),
D356).

### Srinivasan1999

J. Srinivasan, M. W. Trevathan, P. Beroza, D. A. Case, "Application of a
pairwise generalized Born model to proteins and nucleic acids: inclusion
of salt effects," *Theor. Chem. Acc.* **101**, 426–434 (1999).
[doi:10.1007/s002140050460](https://doi.org/10.1007/s002140050460)

### Steele2014

G. L. Steele, D. Lea, C. H. Flood, "Fast splittable pseudorandom number
generators," in *Proceedings of the 2014 ACM International Conference on
Object Oriented Programming Systems Languages & Applications (OOPSLA '14)*
(ACM, 2014), pp. 453–472.
[doi:10.1145/2660193.2660195](https://doi.org/10.1145/2660193.2660195)

Used for: SplitMix, whose 64-bit variant (splitmix64) seeds the state of
the generator of the initial velocities. The mixing constants in the code
are those of the common 64-bit variant, not of the paper.

### Steinbach1994

P. J. Steinbach, B. R. Brooks, "New spherical-cutoff methods for
long-range forces in macromolecular simulation," *J. Comput. Chem.* **15**,
667–683 (1994).
[doi:10.1002/jcc.540150702](https://doi.org/10.1002/jcc.540150702)

Used for: force switching and potential switching as truncations of
nonbonded terms at a cutoff.

### Steuwer2017

M. Steuwer, T. Remmelg, C. Dubach, "LIFT: A functional data-parallel IR
for high-performance GPU code generation," in *2017 IEEE/ACM
International Symposium on Code Generation and Optimization (CGO)*
(IEEE, 2017), pp. 74–85.
[doi:10.1109/CGO.2017.7863730](https://doi.org/10.1109/CGO.2017.7863730)

Used for: the collection ops of `md_alg` kept as IR between passes, a
data-parallel form that later passes rewrite before it is lowered to loops
(D408, #866).

### StillingerWeber1985

F. H. Stillinger, T. A. Weber, "Computer simulation of local order in
condensed phases of silicon," *Phys. Rev. B* **31**, 5262–5271 (1985).
[doi:10.1103/PhysRevB.31.5262](https://doi.org/10.1103/PhysRevB.31.5262)

Used for: the three-body term over the triplets centered on each
particle, each center with each unordered pair of its neighbors within
$a\sigma$, and its form, which vanishes at the cutoff with all its
derivatives (D160).

### Stoddard1973

S. D. Stoddard, J. Ford, "Numerical experiments on the stochastic
behavior of a Lennard-Jones gas system," *Phys. Rev. A* **8**, 1504–1512
(1973).
[doi:10.1103/PhysRevA.8.1504](https://doi.org/10.1103/PhysRevA.8.1504)

Used for: the shifted-force potential, `u(r) − u(r_c) − (r − r_c) u'(r_c)`,
the truncation `force_shift`.

### Sugita1999

Y. Sugita, Y. Okamoto, "Replica-exchange molecular dynamics method for
protein folding," *Chem. Phys. Lett.* **314**, 141–151 (1999).
[doi:10.1016/S0009-2614(99)01123-9](https://doi.org/10.1016/S0009-2614(99)01123-9)

Used for: temperature replica exchange, a protocol of `ensemble`.

### Swope1982

W. C. Swope, H. C. Andersen, P. H. Berens, K. R. Wilson, "A computer
simulation method for the calculation of equilibrium constants for the
formation of physical clusters of molecules: Application to small water
clusters," *J. Chem. Phys.* **76**, 637–649 (1982).
[doi:10.1063/1.442716](https://doi.org/10.1063/1.442716)

Used for: the velocity Verlet integrator (D21).

### Tersoff1988

J. Tersoff, "New empirical approach for the structure and energy of
covalent systems," *Phys. Rev. B* **37**, 6991–7000 (1988).
[doi:10.1103/PhysRevB.37.6991](https://doi.org/10.1103/PhysRevB.37.6991)

Used for: the Tersoff potential, an example of a many-body term.

### Thaler2026

F. Thaler, S. Keller, "GPU-native compressed neighbor lists with a
space-filling-curve data layout," arXiv:2602.19873 (2026).
[doi:10.48550/arXiv.2602.19873](https://doi.org/10.48550/arXiv.2602.19873)

Used for: lists of clusters along a Hilbert curve whose indices are
stored as deltas in nibbles, 3.6 bytes a particle; weighed against the
lists of groups in [neighbor-groups.md](neighbor-groups.md#next).

### ThalerZavadlav2021

S. Thaler, J. Zavadlav, "Learning neural network potentials from
experimental data via Differentiable Trajectory Reweighting," *Nat.
Commun.* **12**, 6884 (2021).
[doi:10.1038/s41467-021-27241-4](https://doi.org/10.1038/s41467-021-27241-4)

Used for: the gradient of an ensemble average with respect to the
parameters of the potential by reweighting stored frames, without
differentiating the trajectory; the scope of M2b (D195).

### Theobald2005

D. L. Theobald, "Rapid calculation of RMSDs using a quaternion-based
characteristic polynomial," *Acta Crystallogr. A* **61**, 478–480 (2005).
[doi:10.1107/S0108767305015266](https://doi.org/10.1107/S0108767305015266)

Used for: the superposition of RMSD (QCP) that MDTraj takes, and the method
for the matrix of RMSDs between frames on a device (roadmap, Section 8).

### Thompson2009

A. P. Thompson, S. J. Plimpton, W. Mattson, "General formulation of
pressure and stress tensor for arbitrary many-body interaction potentials
under periodic boundary conditions," *J. Chem. Phys.* **131**, 154107
(2009).
[doi:10.1063/1.3245303](https://doi.org/10.1063/1.3245303)

Used for: the virial and the pressure of terms of more than two particles
under periodic boundaries, from the forces and the displacements within
a tuple (M1, Section 3.1 of [tuples.md](tuples.md)).

### Thompson2022

A. P. Thompson, H. M. Aktulga, R. Berger, et al., "LAMMPS - a flexible
simulation tool for particle-based materials modeling at the atomic,
meso, and continuum scales," *Comput. Phys. Commun.* **271**, 108171
(2022).
[doi:10.1016/j.cpc.2021.108171](https://doi.org/10.1016/j.cpc.2021.108171)

Used for: identifying LAMMPS, a system discussed in
[prior-art.md](prior-art.md).

### Tian2020

C. Tian, K. Kasavajhala, K. A. A. Belfon, L. Raguette, H. Huang,
A. N. Migues, J. Bickel, Y. Wang, J. Pincay, Q. Wu, C. Simmerling, "ff19SB:
Amino-acid-specific protein backbone parameters trained against quantum
mechanics energy surfaces in solution," *J. Chem. Theory Comput.* **16**,
528–552 (2020).
[doi:10.1021/acs.jctc.9b00591](https://doi.org/10.1021/acs.jctc.9b00591)

Used for: ff19SB, the protein force field of the target of M1 (D65), whose
CMAP terms are corrections of $\phi$ and $\psi$ for each amino acid.

### Tiesinga2021

E. Tiesinga, P. J. Mohr, D. B. Newell, B. N. Taylor, "CODATA recommended
values of the fundamental physical constants: 2018," *Rev. Mod. Phys.*
**93**, 025010 (2021).
[doi:10.1103/RevModPhys.93.025010](https://doi.org/10.1103/RevModPhys.93.025010)

Historical source for values used before D394.
The current defining constants are those of BIPM2019, with the CODATA
2022 vacuum permittivity from Mohr2025.

### Tironi1995

I. G. Tironi, R. Sperb, P. E. Smith, W. F. van Gunsteren, "A generalized
reaction field method for molecular dynamics simulations," *J. Chem.
Phys.* **102**, 5451–5459 (1995).
[doi:10.1063/1.469273](https://doi.org/10.1063/1.469273)

Used for: the reaction field with its potential shifted to zero at the
cutoff, `electrostatics = "REACTION_FIELD"` (D140).

### Tolmachev2023

D. Tolmachev, "VkFFT-A Performant, Cross-Platform and Open-Source GPU
FFT Library," *IEEE Access* **11**, 12039–12058 (2023).
[doi:10.1109/ACCESS.2023.3242240](https://doi.org/10.1109/ACCESS.2023.3242240)

Used for: register radix stages, line tiling, and convolution fusion
(Sections II.B, V.A–B, and V.E).

### Tuckerman1992

M. Tuckerman, B. J. Berne, G. J. Martyna, "Reversible multiple time
scale molecular dynamics," *J. Chem. Phys.* **97**, 1990–2001 (1992).
[doi:10.1063/1.463137](https://doi.org/10.1063/1.463137)

Used for: multiple time steps (r-RESPA), considered for D163.

### Tuckerman1999

M. E. Tuckerman, C. J. Mundy, G. J. Martyna, "On the classical
statistical mechanics of non-Hamiltonian systems," *Europhys. Lett.*
**45**, 149–155 (1999).
[doi:10.1209/epl/i1999-00139-0](https://doi.org/10.1209/epl/i1999-00139-0)

Used for: the invariant measure of the Nosé–Hoover chain, from the
compressibility of its flow (Section 6.3 of the paper).

### Verlet1967

L. Verlet, "Computer 'experiments' on classical fluids. I.
Thermodynamical properties of Lennard-Jones molecules," *Phys. Rev.*
**159**, 98–103 (1967).
[doi:10.1103/PhysRev.159.98](https://doi.org/10.1103/PhysRev.159.98)

Used for: the Verlet integrator, of which velocity Verlet and leapfrog
are forms, and the neighbor list built with a cutoff plus a skin (the
Verlet list).

### VijayKumar1987

S. Vijay-Kumar, C. E. Bugg, W. J. Cook, "Structure of ubiquitin refined at
1.8 Å resolution," *J. Mol. Biol.* **194**, 531–544 (1987).
[doi:10.1016/0022-2836(87)90679-6](https://doi.org/10.1016/0022-2836(87)90679-6)

Used for: PDB entry 1UBQ, the protein of the comparison with GROMACS
(white paper, Section 10.6) and of the tutorial `examples/ubiquitin`.

### Wang2011

L. Wang, R. A. Friesner, B. J. Berne, "Replica exchange with solute
scaling: A more efficient version of replica exchange with solute
tempering (REST2)," *J. Phys. Chem. B* **115**, 9431–9438 (2011).
[doi:10.1021/jp204407d](https://doi.org/10.1021/jp204407d)

Used for: REST2, a protocol of `ensemble`.

### Wennberg2013

C. L. Wennberg, T. Murtola, B. Hess, E. Lindahl, "Lennard-Jones lattice
summation in bilayer simulations has critical effects on surface tension
and lipid properties," *J. Chem. Theory Comput.* **9**, 3527–3537 (2013).
[doi:10.1021/ct400140n](https://doi.org/10.1021/ct400140n)

Used for: particle mesh Ewald for the dispersion with force fields whose
pairs do not follow the geometric rule (D162): the grid sums the geometric
C6, and the direct terms give each pair within the cutoff its own
Lennard-Jones.

### Wilson1995

P. R. Wilson, M. S. Johnstone, M. Neely, D. Boles, "Dynamic storage
allocation: A survey and critical review," in *Memory Management*
(International Workshop IWMM 95, Kinross, UK, 1995), Lecture Notes in
Computer Science, Vol. 986 (Springer, Berlin, Heidelberg, 1995),
pp. 1–116.
[doi:10.1007/3-540-60368-9_19](https://doi.org/10.1007/3-540-60368-9_19)

Used for: the runtime's pool of device memory (D416): a
best-fit allocator with splitting and deferred coalescing of free
neighbors, over the allocations that it takes from the driver.

### Xiao2001

H. Xiao, V. Rokhlin, N. Yarvin, "Prolate spheroidal wavefunctions,
quadrature and interpolation," *Inverse Problems* **17**, 805–838 (2001).
[doi:10.1088/0266-5611/17/4/315](https://doi.org/10.1088/0266-5611/17/4/315)

Used for: $\psi_0^c$ as a series of normalized Legendre polynomials whose
coefficients are the eigenvector of a symmetric tridiagonal matrix, and
its eigenvalue from the integral equation (issue #334, D266).

### Xu2023

K. Xu, Y. Hao, T. Liang, et al., "Accurate prediction of heat
conductivity of water by a neuroevolution potential," *J. Chem. Phys.*
**158**, 204114 (2023).
[doi:10.1063/5.0147039](https://doi.org/10.1063/5.0147039)

Used for: the NEP4 model of liquid water that is the water model of the
validation and the measurements of MDIR's NEP term ([nep.md](nep.md),
Sections 7, 8, 10, and 11, D356).

### Zhang2019

Z. Zhang, X. Liu, K. Yan, M. E. Tuckerman, J. Liu, "Unified efficient
thermostat scheme for the canonical ensemble with holonomic or isokinetic
constraints via molecular dynamics," *J. Phys. Chem. A* **123**, 6056–6079
(2019).
[doi:10.1021/acs.jpca.9b02771](https://doi.org/10.1021/acs.jpca.9b02771)

Used for: the middle scheme of Langevin dynamics with constraints, the
thermostat between the two halves of the drift (F1).

### Zwanzig1954

R. W. Zwanzig, "High-temperature equation of state by a perturbation
method. I. Nonpolar gases," *J. Chem. Phys.* **22**(8), 1420–1426 (1954).
[doi:10.1063/1.1740409](https://doi.org/10.1063/1.1740409)

Used for: the exponential average of the energy difference between two states (D161).

