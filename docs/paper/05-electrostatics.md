# 5. Electrostatics

MDIR computes the electrostatic energy of a periodic system by particle
mesh Ewald (PME) in the smooth form of [[Essmann1995]](references.md#essmann1995), after
[[Darden1993]](references.md#darden1993). This section derives the terms as they are implemented,
the forces and the virial of the reciprocal sum, and how the sum runs on a
device; Sections 5.4 and 5.5 treat the dispersion beyond the cutoff, by a
correction and by the same mesh; Section 5.6 a second kernel of the splitting and the spreading. Internally the energies are in kJ/mol and the Coulomb constant is
$f = 138.93545755023302$ kJ nm/(mol e²), derived from the SI defining
constants [[BIPM2019]](references.md#bipm2019) and CODATA 2022 permittivity
[[Mohr2025]](references.md#mohr2025), whatever the format of the
input: Amber's constant is smaller by a factor 1.0000346 and CHARMM's
larger by 1.0000238, so the electrostatic terms of the same charges differ
from those programs' by these factors (Section 9.1).

The compiler builds each mesh stage for the chosen window, splitting and cell.
The window determines the assignment weights and slopes, the splitting
sets the reciprocal influence, and the cell determines the mapping from
particle positions to grid coordinates (D427).

## 5.1 The splitting

The Coulomb energy of the charges of the cell and their periodic images,
less the pairs that the force field excludes (bonded neighbors, 1–2, 1–3,
and 1–4, whose 1–4 interaction is a scaled term of its own), is split with
$1/r = \mathrm{erfc}(\beta r)/r + \mathrm{erf}(\beta r)/r$
[[Ewald1921]](references.md#ewald1921):

$$
E = E_\text{dir} + E_\text{rec} + E_\text{self} + E_\text{excl} + E_Q .
$$

*Table 5.1. The terms of the splitting.*

| Term | As implemented | Where it runs |
|---|---|---|
| $E_\text{dir}$ | $f\sum_{i<j,\ r_{ij}<r_c}' q_iq_j\big[\mathrm{erfc}(\beta r_{ij})/r_{ij} - s\big]$, $s = \mathrm{erfc}(\beta r_c)/r_c$ under `coulomb_modifier = "POTENTIAL_SHIFT"`, otherwise 0; the prime omits excluded pairs | The loop over pairs, with Lennard–Jones |
| $E_\text{excl}$ | $-f\sum_{(i,j)\ \text{excluded}} q_iq_j\mathrm{erf}(\beta r_{ij})/r_{ij}$, over every excluded pair, without a cutoff | A loop over the tuples of the excluded pairs |
| $E_\text{self}$ | $-f\frac{\beta}{\sqrt\pi}\sum_i q_i^2$ | A constant of the host |
| $E_Q$ | $-f\frac{\pi Q^2}{2V\beta^2}$, $Q = \sum_i q_i$ [[Hub2014]](references.md#hub2014) | A constant of the host, scaled with $1/V$ |
| $E_\text{rec}$ | Section 5.2 | `md.reciprocal` |

The force of the direct sum follows from Section 3.3 with

$$
-\frac{u'(r)}{r} = f q_iq_j\Big[\frac{\mathrm{erfc}(\beta r)}{r^3}
+ \frac{2\beta}{\sqrt\pi}\frac{e^{-\beta^2r^2}}{r^2}\Big],
$$

and that of an excluded pair with

$$
-\frac{u'(r)}{r} = f q_iq_j\Big[\frac{2\beta}{\sqrt\pi}\frac{e^{-\beta^2r^2}}{r^2}
- \frac{\mathrm{erf}(\beta r)}{r^3}\Big] .
$$

The term $E_Q$ removes the
energy of the uniform background that neutralizes a net charge; its
virial is $3E_Q$, which makes its pressure $E_Q/V$, and its value at the
volume of the step is $E_Q(V_0)\,V_0/V$.

**Parameters** (D71). $\beta$ is given, or found by bisection such that
$\mathrm{erfc}(\beta r_c)$ equals a tolerance, $10^{-5}$ by default:
100 halvings of $[0, h]$, $h$ doubled from 1 nm⁻¹ until
$\mathrm{erfc}(h r_c)$ is below the tolerance. The grid has $K_a$
points along axis $a$, the smallest even number of at least
$L_a/h_\text{max}$ whose prime factors are 2, 3, 5, and 7, with
$h_\text{max} = 1.2$ Å; or it is given. The order $n$ of the B-splines is
4, 6, or 8 (4 by default), and the grid needs at least $2n$ points along
each axis. A charge of 100 e or more is rejected, since the deterministic
mode adds the grid in fixed point at the scale $2^{40}$.

## 5.2 The reciprocal sum

The approved decomposition for #452 is described in
[Reciprocal sums as differentiable primitives](../reciprocal-primitives.md),
D388. It declares the spread/gather transposes
and the window-curvature terms needed by force matching. This design
changes no implemented reciprocal method or measured
performance result.

The [slice-2 implementation record](../reciprocal-grid.md),
D392, begins the structured grid maps and paired reductions.
Their explicit scalar kernels retain the energy's spectral pairing rather
than changing it to a particle reduction. Admission of a reciprocal chain
requires its separate primal and derivative gates.

Slice 1 of #452 provides a checked structural particle-grid relation,
D390 ([implementation record](../reciprocal-stencils.md)).
Structured spreading and gathering share a window body and declare their
linear transposes and JVPs. Position and cell requests without a rule fail
by operand name. This semantic slice changes no reciprocal execution or
measured rate; the opt-in chain follows in slice 2.

With the structure factor $S(\mathbf m) = \sum_j q_j e^{2\pi
i\,\mathbf m\cdot\mathbf x_j}$ over the reciprocal vectors $\mathbf m$ of
the cell, which for an orthorhombic cell are $m_a = k_a/L_a$ with integer
$k_a$ and for a triclinic one, whose vectors are the rows of the
lower-triangular $H$, $\mathbf m = H^{-1}\mathbf k$ (D123, D125; on a device the
Gaussian is computed at each point, as it is not a product of a factor for
each axis),

$$
E_\text{rec} = \frac{f}{2\pi V}\sum_{\mathbf m\neq 0}
\frac{e^{-\pi^2 m^2/\beta^2}}{m^2}\,\lvert S(\mathbf m)\rvert^2 .
$$

**Interpolation.** With the scaled fractional coordinate
$u_{aj} = K_a x_{aj}/L_a$, the smooth PME interpolates each exponential
by cardinal B-splines $M_n$ of order $n$:

$$
e^{2\pi i k_a u_a/K_a} \approx b_a(k_a)\sum_{l\in\mathbb Z} M_n(u_a - l)\,e^{2\pi i k_a l/K_a},
\qquad
b_a(k) = \frac{e^{2\pi i (n-1)k/K_a}}{\sum_{j=0}^{n-2} M_n(j+1)\,e^{2\pi i kj/K_a}} .
$$

The charges are spread on the grid,

$$
Q(\mathbf l) = \sum_j q_j \prod_{a} M_n(u_{aj} - l_a - p_aK_a)
$$

summed over the periodic shifts $p_a$, so that $S(\mathbf m)\approx
b_1(k_1)b_2(k_2)b_3(k_3)\,\hat Q(\mathbf k)$ with $\hat Q$ the discrete
Fourier transform of $Q$. Then

$$
E_\text{rec} \approx \tfrac12\sum_{\mathbf k\neq 0} B(\mathbf k)\,C(\mathbf k)\,\lvert\hat Q(\mathbf k)\rvert^2,
\qquad
B = \prod_a\lvert b_a(k_a)\rvert^2,\quad
C = \frac{f}{\pi V}\,\frac{e^{-\pi^2 m^2/\beta^2}}{m^2},\quad C(0) = 0 .
$$

The energy is a quadratic form in the spread grid: with
$\hat Q = \mathcal F Q$ and the real diagonal influence map $D$ of
$B C$, it is $E_\text{rec} = \tfrac12\langle\mathcal F Q,
D\mathcal F Q\rangle_\mathrm H$ when the last axis is stored as a
half-spectrum. The pairing weights each interior last-axis frequency
twice, its zero frequency once, and its Nyquist frequency once when
$K_3$ is even. The variation is
$\delta E_\text{rec} = \langle D\mathcal F Q,
\mathcal F\delta Q\rangle_\mathrm H
= \langle\mathcal F^\dagger D\mathcal F Q,
\delta Q\rangle$, so the inverse transform is the transpose needed to
return the grid potential to the particles. Both directions are
unnormalized, as the quadratic form above requires.
The adjoint identity is on the half-spectra of real grids: the zero plane
and, for even $K_3$, the Nyquist plane obey Hermitian symmetry across the
first two axes. The inverse of an arbitrary packed complex array is outside
this contract.
This derivation underlies the declared `md_exec.linear_transform`
adjoint (D306, #480) and the pure `md.linear_transform` with the
opposite transform as its declared transpose (D319,
#502). The semantic operand and result are respectively the real grid
`tensor<K1xK2xK3xT>` and the half-spectrum
`tensor<K1xK2x(K3/2+1)xcomplex<T>>`, with matching $T$ of f32 or f64,
reversed for the backward direction.
The shapes, directions, and pairing are checked before lowering. For a
variation $\delta Q$ and a valid half-spectrum $Y$, the chain rule gives
$\delta\langle\mathcal F Q,Y\rangle_\mathrm H
=\langle\delta Q,\mathcal F^\dagger Y\rangle$; thus the cotangent of
the forward transform is the backward transform without a factor of the
grid size. Reversing the roles gives the forward transform as the
backward one's transpose. D341 (#526) packs these values
into distinct flat real buffers, storing each complex number as adjacent
real and imaginary components. The backward execution transform may
overwrite its packed input, so the bridge uses a private copy of the
immutable semantic value. The composition with spreading, influence
mapping, and gathering remains #452. Bufferization and ownership-based
deallocation establish the lifetimes of the packed host buffers before
optional device placement adds its own allocation, data-dependent copies,
and release. The GPU bridge stages through host buffers; each host-device
copy currently synchronizes both runtime streams through `finish()`.
Device-resident composition with dependency-scoped waits remains #580
under #567, so this host-boundary bridge is only part of #526. The current
potential is still `md.reciprocal`.

The driver computes the moduli $\lvert b_a\rvert^2$ in f64 from the
recursion of $M_n$ and passes them as a table. Under `influence =
"OPTIMAL"` it multiplies them by $\lambda^2$ with $\lambda = S_n(x)/S_{2n}(x)$,
$S_p(x) = \sum_{j=-50}^{50}\big(x/(x+\pi j)\big)^p$, and $x = \pi k/K$, a
factor of the aliasing of the B-splines that brings the energy of the grid
closer to the Ewald sum [[Ballenegger2012]](references.md#ballenegger2012); the default is the influence
function of [[Essmann1995]](references.md#essmann1995). With $\hat U(t) =
(\sin\pi t/\pi t)^n$, the transform of the B-spline over a spacing, Poisson
summation gives $\lvert b_a(k)\rvert^2 = 1/(\hat U^2 S_n^2)$ at every order,
so that $\lvert b_a\rvert^2\lambda^2 = \hat U^2(k/K)/\big(\sum_j\hat U^2(k/K + j)\big)^2$:
`"OPTIMAL"` is eq. 4.2 of [[Ballenegger2012]](references.md#ballenegger2012),
to the truncation of its sums at $\lvert j\rvert \le 50$ ($3.2\times10^{-7}$ at order
4, $4\times10^{-15}$ at order 8).

**The influence function optimal for the forces** (D304).
Analytic differentiation gives the exact gradient of the energy of the grid
for any influence function $G$, so $G$ may be chosen for the accuracy of
the forces alone. For two unit charges, the mesh force is a sum over the
points $\mathbf k$ of the grid and the aliases $\boldsymbol\nu = \mathbf k +
\mathbf J\odot\mathbf K$, $\mathbf J\in\mathbb Z^3$, of the wave vectors
$\tilde{\mathbf m}_\mathbf J$. Its mean-square deviation from the force of
the Ewald sum, averaged over the place of the pair relative to the grid and
integrated over their separation, is quadratic in each $G(\mathbf k)$; its
minimum is eq. 2.28 of [[Ballenegger2012]](references.md#ballenegger2012),

$$
G(\mathbf k) = \frac{f}{\pi V}\,
\frac{\sum_\mathbf J\hat U^2(\boldsymbol\nu)\,e^{-\pi^2\tilde m_\mathbf J^2/\beta^2}}
{\big(\sum_\mathbf J\hat U^2(\boldsymbol\nu)\big)\big(\sum_\mathbf J\hat U^2(\boldsymbol\nu)\,\tilde m_\mathbf J^2\big)},
$$

with $\hat U^2(\boldsymbol\nu) = \prod_a\hat U^2(\nu_a/K_a)$, which `influence =
"P3M"` takes with $\max_a\lvert J_a\rvert \le 2$. The average is that of
uncorrelated charges: it leaves out the force of a charge on itself and
the correlations of a liquid. In an orthorhombic cell the three sums
factor over the axes, $G = (f/\pi V)\prod_aF_a/\sum_a\langle\tilde m_a^2\rangle$
with $F_a = \sum_ju_{a,j}e^{-\pi^2\tilde m_{a,j}^2/\beta^2}/S_a$ and
$\langle\tilde m_a^2\rangle = \sum_ju_{a,j}\tilde m_{a,j}^2$, the weights
$u_{a,j} = \hat U^2(\nu_{a,j}/K_a)/S_a$ normalized by $S_a = \sum_j\hat
U^2(\nu_{a,j}/K_a)$: the arithmetic of the separable factors below, with
$\langle\tilde m_a^2\rangle$ in the place of $m_a^2$. The virial follows by
the same argument as below, each alias moving under the strain:
$W_{ab} = \sum E_\mathbf k\big(\delta_{ab} - (2\pi^2/\beta^2)A_{ab} -
2B_{ab}/\mathrm{tr}\,B\big)$, $A$ and $B$ the means of $\tilde m_a\tilde m_b$
under the weights $u\,e^{-\pi^2\tilde m^2/\beta^2}$ and $u$. On JAC and
Cellulose at $\beta$ = 0.39467 Å⁻¹ it lowers the relative force error
$\Delta$ (Section 5.6) of `"OPTIMAL"` by 0.05% at about 1 Å and by up to 2%
on grids of 2 Å, and that of `"SPME"` by 2 to 3% at about 1 Å and by 2 to
6% at order 6, but raises it by 3 to 4% on grids of order 4 of 1.5 to 2 Å
(`docs/pme.md`, Section 1.1). A triclinic cell is refused (#475). Both
front ends select the influence function,
and the order of the splines: the control file with `influence` and
`order` of `[pme]`, the Python model with `System.pme_influence` and
`System.pme_order` (D246).

**Real transforms.** $Q$ is real, so $\hat Q(-\mathbf k) =
\overline{\hat Q(\mathbf k)}$ and a real-to-complex transform stores
$k_3 \in [0, K_3/2]$. Each stored point is weighted by $h = \tfrac12$ at
$k_3 = 0$ and, when $K_3$ is even, at $k_3 = K_3/2$, and by $h = 1$
elsewhere, so that $E_\text{rec} = \sum_\text{stored} h\,BC\lvert\hat Q\rvert^2$.

**Forces.** Write $E_\text{rec} = \tfrac12\sum_\mathbf l Q(\mathbf l)\,
(\theta\star Q)(\mathbf l)$, where $\theta$ is the inverse transform of
$BC$ and $\star$ the circular convolution. Since $\theta$ is symmetric,

$$
F_{ja} = -\frac{\partial E_\text{rec}}{\partial x_{ja}}
= -q_j\,\frac{K_a}{L_a}\sum_{\mathbf l}\phi(\mathbf l)\,
M_n'(u_{aj} - l_a)\prod_{b\neq a}M_n(u_{bj} - l_b),
$$

with $\phi = \theta\star Q$, the unnormalized backward transform of
$BC\hat Q$, and $M_n'(u) = M_{n-1}(u) - M_{n-1}(u-1)$.

**Virial.** Under a homogeneous strain $\varepsilon$ of the cell a
reciprocal vector changes as $m_a\to m_a - \varepsilon_{ab}m_b$, so
$\partial m^2/\partial\varepsilon_{ab} = -2m_am_b$, and
$\partial V/\partial\varepsilon_{ab} = V\delta_{ab}$. The term of
$\mathbf m$, $E_\mathbf m = \tfrac12 BC\lvert\hat Q\rvert^2$, depends on the
strain through $1/V$ and through $e^{-\pi^2m^2/\beta^2}/m^2$, while
$\hat Q$ does not, the fractional coordinates being fixed. With
$\mathsf W = -\partial E/\partial\varepsilon$,

$$
W_{ab} = \sum_{\mathbf m\neq 0} E_\mathbf m\Big[\delta_{ab} - 2\Big(\frac{1}{m^2} + \frac{\pi^2}{\beta^2}\Big)m_am_b\Big],
\qquad
\mathrm{tr}\,\mathsf W = \sum_{\mathbf m\neq0}E_\mathbf m\Big(1 - \frac{2\pi^2m^2}{\beta^2}\Big).
$$

The isotropic barostat and the log use the trace, the semi-isotropic
barostat the diagonal (Section 6.4).

**Separable factors** (D104). For an orthorhombic cell the Gaussian
factorizes, $e^{-\pi^2m^2/\beta^2} = \prod_a e^{-\pi^2m_a^2/\beta^2}$, and
so does $B$. A kernel therefore computes, at each evaluation, for each
point of each edge, $m_a$, $m_a^2$, and $t_a = e^{-\pi^2m_a^2/\beta^2}
\lvert b_a\rvert^2$ (the first edge also times $f/(\pi V)$), in f64,
each rounded once to the type of the grid; the product with the
transform then needs $BC = t_1t_2t_3/m^2$ and no exponential per point.
The tables follow the cell under a barostat at the cost of one small
kernel, 3 µs a step on Cellulose.

## 5.3 On a device

*Table 5.2. The kernels of the reciprocal sum on a device, in order. The
type of the grid is f32 in the mixed and single modes and f64 in double
precision (D78).*

| Step | Kernel | Method |
|---|---|---|
| Places | `weights` | A thread a particle writes the first point and the fraction $w$ along each axis, six values (D109). The fractional coordinate $x\cdot(1/L) - \lfloor x\cdot(1/L)\rfloor$ is computed in f64, its product with $K$ and the fraction within a point in the type of the grid; the first point is $(\lfloor u\rfloor - n + 1)\bmod K$ |
| Spreading | `spread_bricks` | Order 4 in f32: a warp a particle; lane $16c+4b+a$ adds the points $(a,b,c)$ and $(a,b,c+2)$ of its $4^3$ points into *bricks* of $4\times4$ points in $x$ and $y$ with $z$ inside, by `red.global.add.f32`. A lane computes its weight from $w$ in closed form: $\tfrac{(1-w)^3}{6}$, $\tfrac{3w^3-6w^2+4}{6}$, $\tfrac{-3w^3+3w^2+3w+1}{6}$, $\tfrac{w^3}{6}$ for the points 0 to 3, what the recursion gives to $3\times10^{-16}$ |
| | Copy | The bricks are copied into the grid of the transform through block memory, a tile with rows of 17 values to avoid bank conflicts, and set to zero after the barrier, so they need no clearing kernel (D108) |
| | Tiles | `bin`, `spread_tiles`: the particles binned by their first point into bins of $g^3$ points, a block a bin adds into a tile of $(g + n - 1)^3$ points in block memory and the tile into the grid, by atomics; the default outside the deterministic mode for a grid in f32 of at least 500,000 points, B-splines or the prolate window (Section 5.6) (D282, below) [[Shih2021]](references.md#shih2021) |
| | Otherwise | Orders 6 and 8, or f64, without tiles: a thread for each particle and point along $z$, with floating-point atomics; in the deterministic mode the products $q\prod M$ are scaled by $2^{40}$, rounded to 64-bit integers, added with integer atomics, and scaled back, so the grid does not depend on the order of the threads [[LeGrand2013]](references.md#legrand2013) (D70, D84) |
| Transform | cuFFT | Real-to-complex and back, in the type of the grid; plans are cached and bound to the stream of the kernels |
| Tables | `tables` | The separable factors of Section 5.2 |
| Product | inverse load, `scale`, or `convolve` | $\hat Q\leftarrow BC\,\hat Q$. When the energy or the virial is requested, `convolve` also sums $E_\mathbf m$ and the six components of $\mathsf W$: a block of 128 threads reduces in the type of the grid, stores its sums in f64, and one block adds the blocks in f64, in an order that depends only on the size of the grid; the host copies seven numbers |
| Gathering | `gather_weights` | Order 4 in f32: four threads a particle; each recomputes the splines and their slopes from the stored fractions by the unrolled recursion, in the type of the grid, and the four sum by shuffles (D102). Otherwise four lanes a particle for order 4 and eight for 6 and 8, which recompute the places |

For a force-only Gaussian Coulomb evaluation in mixed precision on a
rectangular cell, the inverse cuFFT load can form $BC\,\hat Q$ directly
from the per-axis tables (D433). At zero frequency
the product is zero. This avoids writing and rereading the scaled complex
grid. Energy and virial reductions and derivatives in the charges keep
the separate product. The mesh and its accuracy are the same up to rounding.

The fraction along the cell stays f64 because a position of a large cell
in f32 would lose the digits that place it within a point: the product
with $K$ in f32 resolves a point to $K\,2^{-24}$, $1.6\times10^{-5}$ of a
point for $K = 270$ (D78, amended).

On the host every step is a parallel loop under OpenMP, in the type of
the forces as on a device (f32 in the mixed mode), and its result does not
depend on the number of threads (D271). The charges are
added in fixed point by integer atomics from a loop over the particles,
whose sum does not depend on their order. The FFT is pocketfft
[[Reinecke2019]](references.md#reinecke2019) (real-to-complex along $z$
and complex along $y$ and $x$, with cached plans), called for blocks of
lines from a loop over the lines of each pass; each line is transformed by
the same code whatever thread takes it, in f64. The product is a loop over
the rows of the grid, the Gaussian influence of a rectangular cell from the
factors of its edges as on a device, its energy and virial added over the
rows in the fixed order of the CPU's reductions (D171), and only on the
steps that write them. The gathering is a loop over the particles.

**Cost.** On Cellulose (408,609 atoms, a grid of 270 × 126 × 126) the
places take 27 µs a step, the additions 214, the copy and the clearing 63
(304 µs in all), the two transforms 292, the product with the virial 30,
and the gathering 90 (RTX 3090; medians of a launch, from D102, D104,
D108, and D109).

**Tiles** (D282). The sum $Q(\mathbf l) = \sum_j q_j\prod_a
M_n(u_{aj} - l_a - p_aK_a)$ may be taken in any partition of the
particles. Bin them by their first point $s_{aj} = (\lfloor u_{aj}\rfloor
- n + 1)\bmod K_a$, the bin $\lfloor s_{aj}/g\rfloor$ along each axis; since
$M_n$ vanishes outside $(0, n)$, a particle of the bin with first point
$g\,\mathbf b$ adds only to the points $g\,\mathbf b + \mathbf t$, $0 \le
t_a < g + n - 1$, wrapped once around the grid at most where $K_a \ge g +
n - 1$. A block accumulates these $(g + n - 1)^3$ partial sums in its own
memory, and the grid is the sum of the tiles, each point of it in at most
$2^3$ of them. The terms and their products are those of the bricks; only
the order of the floating-point additions changes, so the grid agrees
with them to the rounding of the sums, as two runs of the bricks do. This
is the binned, blocked spreading of cuFINUFFT
[[Shih2021]](references.md#shih2021). The particles are binned at each
evaluation into runs of a fixed length per bin, twice the mean
occupancy and 8 more, with an overflow list that one more block adds
directly, so that no scan or sort of the bins is needed; the lanes of a
warp in the same bin share one atomic for their ranks. A block adds to its
tile by atomics of block memory, which on sm_89 are a compare-and-swap
loop: more warps on a tile wait on each other, so a bin of $8^3$ takes 128
threads. The device atomics fall from $n^3$ a particle to about $(1 + (n
- 1)/g)^3$ a grid point, 24 to at most 11 million a step on Cellulose; the grid
must be zeroed first, which the bricks do not need. The deterministic
mode keeps its fixed-point kernel. On the Amber suite in mixed precision
(RTX 4090) the spreading of order 4 takes 95 µs a step on Cellulose
against 165 with the bricks, and 279 against 539 on STMV, the step 0.95
and 0.94 times as long; at orders 6 and 8 the step takes 0.79 to 0.85
times as long on Factor IX, Cellulose, and STMV. Below 500,000 points the
bins are too few to occupy a device (JAC, 512 bins: 1.00 to 1.01 times the
step at order 4 on an RTX 4090, 1.05 on an RTX PRO 6000), and in f64 the
tiles are slower (1.01 to 1.02); neither is tiled by default (the tables
are in `docs/pme.md`, Section 3.3; the conditions of the tiles are
derived in Section 8.5). The gathering is not tiled: in the
prototype of #334 tiles did not pay there at order 4 (#411).

**Particles without a coefficient.** A particle with $q_j = 0$ adds
nothing to $Q(\mathbf l)$, and its force,

$$
\mathbf F_j = -\frac{\partial E_\text{rec}}{\partial\mathbf x_j}
= -q_j\sum_{\mathbf l}\phi(\mathbf l)\,\nabla_j\prod_a M_n(u_{aj} - l_a),
$$

with $\phi$ the grid after the product with $BC$ and the backward
transform, is zero; the energy and the virial are functions of $\hat Q$
alone. The sums of the mesh therefore run over $\mathcal J_q$ and
$\mathcal J_c$ (D262): the oxygen of a
four-site water (OPC, TIP4P-Ew) has no charge, and the hydrogens and the
virtual site of a water no coefficient of the dispersion. Under
`[free_energy]` the charges are $q_j(1 - a_j\lambda_\text{C})$ (Section
6.8), zero at every $\lambda_\text{C}$ where $q_j = 0$, and the share of
particle $j$ in $\partial U/\partial\lambda_\text{C} = \sum_j
(\partial U/\partial q_j)(-a_jq_j)$ is zero too; the sets are taken from
the charges of the topology, not from the scaled ones, so that a particle
that $\lambda_\text{C} = 1$ decouples stays in them. The restriction is
exact: in the deterministic mode the grid is the same sum of integers and
every force the same product, and the run is the same to the bit. The
potential at the particles, $\partial E_\text{rec}/\partial q_j$, is not
zero where $q_j$ is; where the derivative in the charges asks for it, it
is gathered at every particle.

A set is a field of the particles, its first entries the places of its
members in ascending order and the rest $-1-j$ for each other particle
$j$; it is made from the
topology and made again, by counting in chunks of 256 places and a prefix
sum, wherever the particles take a new order (at the start and at each
segment), so that it follows the order of the particles. A kernel takes
an entry of the set where it took a particle. In the gathering a warp
whose first entry is past the last member skips the sum and stores the
forces of zero of the particles it holds: the gathering writes every
force. Where a set holds more than half the particles, a device gathers
every particle instead, as without a set: the oxygen of a four-site water
sits beside its virtual site in the order of the particles, and a warp
reads the points of the grid of both at once, so that the oxygen costs
almost nothing there, while a warp of the set reads those of more
waters. On 103,292 OPC waters (RTX 4090, mixed precision) the
reciprocal sum takes 241 µs a step where it took 274, against 225 for as
many TIP3P waters; with the mesh of the dispersion as well, on 31,808 OPC
waters the two sums take 163 µs where they took 203. A model with no such
particle, or with tunable parameters that could move a coefficient across
zero, has no set, and its kernels are those of before.

**Accuracy.** On Cellulose the reciprocal energy in mixed precision is
30206.42227 kcal/mol against 30206.42041 in double precision, a relative
difference of $6\times10^{-8}$ (D104). Section 9 compares the terms with
sander and with a direct Ewald sum.

### Five-pass Gaussian convolution (D435)

At fixed fractional coordinates the Gaussian mesh energy of Section 5.2
is quadratic in $Q$. Its first variation at fixed cell is
$\delta E_\text{rec}=\langle\delta Q,\mathcal F^\dagger D\mathcal FQ\rangle$.
The gather contracts this grid potential with the position derivatives of
the assignment weights. Because $D$ acts on each frequency independently,
one block can complete the last forward axis of a line, consume each
coefficient, and invert that axis before the line leaves the block.
[[Tolmachev2023]](references.md#tolmachev2023) [[CuFFTDxExamples]](references.md#cufftdxexamples)

For even $K_3$, pack each adjacent pair of charges as
$u_j=Q_{2j}+iQ_{2j+1}$ and transform the $M_z=K_3/2$ complex values.
For $r=\hat u_k$ and $s=\overline{\hat u_{(-k)\bmod M_z}}$, the transforms
of the even and odd subsequences are $(r+s)/2$ and $(r-s)/(2i)$.
Consequently the forward Z pass writes $[r+s-iW_{K_3}^k(r-s)]/2$,
with $\Re\hat u_0-\Im\hat u_0$ in the Nyquist slot. The last inverse pass
recombines the two subsequences with the conjugate phase and omits the
half in their reconstruction. For a tilted cell, the radial factor can differ
between transverse conjugate partners on a Nyquist plane. After inverse X
and Y, the real inverse uses the real parts of the Z endpoints at zero and
Nyquist when reconstructing the packed zero frequency. Its unnormalized $M_z$-point inverse then
has the required gain $K_3$. The logical half-spectrum has $H_z=M_z+1$
columns. Row $(x,y)$ starts at complex slot $(xK_2+y)P_z$, where
$P_z=4\lceil H_z/4\rceil$. Padding never enters a transform or a sum.
[[Govindaraju2008]](references.md#govindaraju2008)

The middle passes are Y forward, fused X, and Y inverse. To transform a
line of length $A_0 B_0$, write its spatial index as $b+B_0a$ and its
frequency as $p+A_0q$. Expanding their product in the Fourier exponent
leaves three factors, $W_{A_0}^{ap}$, $W_{A_0 B_0}^{bp}$, and
$W_{B_0}^{bq}$. A register transform at fixed $b$ gives $p$, a
shared-memory exchange applies the middle phase and groups common $p$,
and the second register transform gives $q$. Register stages resolve one
radix digit at a time in Stockham order. Adjacent lanes own neighboring
Z slots in the strided passes. Global memory transfers use a pair of f32
values at each complex index. This groups the real and imaginary components
in one vector access while preserving the butterfly evaluation order. In X, the inverse follows the same
factorization in reverse order after the in-register diagonal product.
[[Govindaraju2008]](references.md#govindaraju2008) [[Tolmachev2023]](references.md#tolmachev2023)

On an observed step, let $E_{\mathbf m}$ denote the mode energy including
its Hermitian weight. Holding fractional coordinates fixed under homogeneous
strain keeps the assignment and the integer-index spline correction fixed.
Differentiating the volume prefactor contributes
$E_{\mathbf m}\delta_{ab}$ to the virial. Differentiating
$\exp(-\pi^2m^2/\beta^2)/m^2$ through the inverse cell gives, in total,
$\mathsf W_{ab}(\mathbf m)=E_{\mathbf m}[\delta_{ab}
-2m_am_b(m^{-2}+\pi^2/\beta^2)]$ for $m>0$. The zero mode contributes
zero. The X pass takes the squared modulus before multiplication, with
weight one on the two end planes and two in the interior. Each warp
reduces the energy and six tensor components. The block writes seven
partials, and one final block sums them in f64.

## 5.4 The long-range correction of dispersion

Beyond the cutoff the attraction of Lennard–Jones is not zero. With the
particles uniform beyond $r_c$ at the density $N/V$, the missing energy
of a pair potential $-C_6/r^6$ is [[AllenTildesley2017]](references.md#allentildesley2017) [[Shirts2007]](references.md#shirts2007)

$$
E_\text{disp} = \frac{N}{2}\,\frac{N}{V}\int_{r_c}^\infty 4\pi r^2\Big(-\frac{\langle C_6\rangle}{r^6}\Big)\,dr
= -\frac{2\pi}{3}\,\frac{N^2\langle C_6\rangle}{V r_c^3},
$$

and the missing virial, from $\mathbf d\otimes\mathbf K$ over the same
pairs, is $\mathrm{tr}\,\mathsf W_\text{disp} = 6E_\text{disp}$, a
pressure of $2E_\text{disp}/V$. The repulsion is left out.

**Why the virial is $6E_\text{disp}$, not $3E_\text{disp}$.** As
$E_\text{disp}\propto 1/V$, its own derivative gives only
$-dE_\text{disp}/d\ln\mu = 3E_\text{disp}$ under a scaling of the cell by
$\mu$. The rest is the boundary of the cutoff. Under a plain cutoff a pair
that a scaling carries across $r_c$ changes the truncated energy by
$u(r_c) = -C_6/r_c^6$, which the virial of the truncated sum does not see. At a uniform density, the pairs in the shell
that a scaling by $\mu$ moves across are
$\tfrac{N^2}{2V}\,4\pi r_c^2\cdot r_c\,d\ln\mu$, so the truncated energy
changes by $\tfrac{2\pi N^2}{V}\tfrac{\langle C_6\rangle}{r_c^3}\,d\ln\mu =
-3E_\text{disp}\,d\ln\mu$ beyond its virial. With the tail's own change,
the energy outside the virial of the truncated sum changes by
$-6E_\text{disp}\,d\ln\mu$, which is what
$\mathrm{tr}\,\mathsf W_\text{disp} = 6E_\text{disp}$ counts. The
counts of the work of the barostat that take the virial (Section 6.4) are
therefore consistent with the energy of the log, while the exact count,
which evaluates the truncated energy at the scaled positions and so sees
the pairs that cross, adds the tail's change alone,
$E_\text{disp}(V') - E_\text{disp}(V)$.

For a run from
a topology, $C_6 = 4\varepsilon\sigma^6$ and the average counts the pairs
of types and subtracts the excluded pairs, as GROMACS does
[[GromacsManual2025]](references.md#gromacsmanual2025):

$$
\langle C_6\rangle = \frac{\sum_{a,b} N_a(N_b - \delta_{ab})\,C_{6,ab} - 2\sum_\text{excluded} C_{6,ij}}{N(N-1) - 2N_\text{excluded}} .
$$

For a potential given as an expression, $C_{6,ab}$ is $-r^6u_{ab}(r)$
evaluated at $10^4r_c$ and checked against its value at $10^3r_c$ to
$10^{-9}$. Both terms are constants of the host at the volume of the
start, scaled by $V_0/V$ as the cell changes.

**Pair terms over a topology** (D209). A term
`[[energy.pair]]` over the pairs of a topology, such as an NBFIX written
in the control file as $u(\sigma',\varepsilon') - u(\sigma,\varepsilon)$
over two groups, has a tail of its own, of any form. With the same uniform
density, the pairs $\{i,j\}$ that the term counts (its groups select them
and the topology does not exclude them) add

$$
E_\text{tail} = \nu\,\frac{4\pi}{V}\sum_{\{i,j\}} I_{ij},
\qquad I_{ij} = \int_{r_c}^\infty r^2u_{ij}(r)\,dr,
\qquad \nu = \frac{N^2}{N(N-1) - 2N_\text{excluded}},
$$

where $\nu$ is the factor that $N^2\langle C_6\rangle$ above gives each
pair, so that both corrections follow one convention; for
$u = -C_6/r^6$, $E_\text{tail}$ is $E_\text{disp}$. The virial is the
work that the pairs beyond $r_c$ would do under a scaling of the cell,
$-\nu(4\pi/V)\sum\int_{r_c}^\infty r^3u'_{ij}\,dr$, which by parts,
as $r^3u_{ij}\to0$, is

$$
\mathrm{tr}\,\mathsf W_\text{tail} = \nu\,\frac{4\pi}{V}\sum_{\{i,j\}}\big(3I_{ij} + r_c^3u_{ij}(r_c)\big).
$$

The term $3I_{ij}$ is the tail's own change, $-dE_\text{tail}/d\ln\mu$, and
$r_c^3u_{ij}(r_c)$ the shell of pairs that a scaling carries across the
cutoff, as derived above; for $-C_6/r^6$, $r_c^3u(r_c) = 3I$ and
$\mathrm{tr}\,\mathsf W_\text{tail} = 6E_\text{tail}$. The tail is
part of the potential energy as a function of the constants of the term,
$\xi$ and $\boldsymbol\lambda$, and of $V$: $U = U_{r<r_c}(\mathbf x;\xi) +
E_\text{tail}(V;\xi)$. So $\partial F/\partial\xi =
\langle\partial U/\partial\xi\rangle$ (Section 6.8) includes
$\partial E_\text{tail}/\partial\xi$, and so do $dH/d\lambda$, the
energies of the states of `[free_energy]`, and the derivatives of
`observe`. At constant volume it shifts the mean force by a constant and
leaves its covariance with any observable unchanged; at constant pressure
it varies as $1/V$. Without it, a correction term would leave out the
long-range part of what it changes: 0.80 kcal/mol at $\sigma'$ = 3.7 Å on
150 + 150 particles, and the pressure and the density of NPT with it:
1.1% of the volume of 250 + 250 such particles at 100 K, which the tail
restores to that of `[ nonbond_params ]` within 0.2 standard errors.

Pairs whose particles agree in all that the expression reads (the type,
the charge if it reads $q$, the parameters of each particle, the flags of
the groups) have the same $I_{ij}$, so the sum runs over pairs of such
classes, their counts products less the excluded pairs. In
$s = r_c/r$,

$$
I = r_c^3\int_0^1 u(r_c/s)\,s^{-4}\,ds,
$$

whose integrand for $u = \sum_k a_kr^{-k}$ is
$\sum_k a_kr_c^{3-k}s^{k-4}$, a polynomial in $s$ for integers
$k\ge4$. The adaptive Gauss–Kronrod rule of 7 and 15 points
[[Piessens1983]](references.md#piessens1983) integrates a polynomial of
degree up to 13 exactly on its first interval, with an estimate of the
error at round-off, so the tail of a Lennard-Jones ($s^2$ and $s^8$) or of
$r^{-8}$ is its closed form to round-off, and any other expression is
integrated adaptively to $10^{-13}$ relative. The error is relative to the
integral or to the size of the terms that the expression sums, whichever
is larger: the size takes every sum and difference over the absolute values
of its operands. A correction that is the difference of two potentials,
such as an NBFIX at the force field's own $\sigma$ and $\varepsilon$ where a
fit begins, has a tail of 0 and values at the level of the rounding of the
two terms, which no error relative to the value could reach. The integral
converges only if $r^3u(r)\to0$; the driver requires $r^3u$ to fall by at
least a decade per decade of $r$ from $10^3r_c$ to $10^6r_c$, counting a
value within $10^{-12}$ of the size of its terms as 0, and refuses the term
otherwise, as it refuses a term of the time, which has no constant tail.
Such a term is left out with a warning under the default correction, and
refused when the control file asks for the correction; `dispersion_correction
= "NONE"` in the term leaves it out explicitly. Leaving a term out
removes $E_\text{tail}(V;\xi)$ of that term from $U$: the sampled
potential is then its energy within $r_c$ alone, and the pressure,
$-\partial F/\partial V$, loses that term's
$\mathrm{tr}\,\mathsf W_\text{tail}/3V$, while the energy, forces,
and virial of its pairs within $r_c$ are unchanged. A term that
decays as $r^{-3}$ or more slowly, such as $1/r$, has no such limit at a
uniform density and needs a lattice sum instead. The Python model takes
the same choices (D222): a correction that is set on
the system, or a term that asks for its tail, is the control file's key
given, and a term's own `None_` its opt-out, except that under a
switch its default correction is off with a warning rather than an error,
so that its default system, which switches, compiles; the difference of the
default and the opt-out of a term $-c_8/r^8 - ae^{-r/l}/r^4$ is its
$E_\text{tail}$ and $\mathrm{tr}\,\mathsf W_\text{tail}$ to
$4\times10^{-13}$ relative, against a quadrature in $\ln r$ of its own.
The derivatives in $\xi$ and $\lambda$ are central differences of the
integral, extrapolated to a zero step (Richardson), on the host.

The topology's correction leaves its repulsion out, as Amber and GROMACS
do, while a pair term's tail is its whole expression: an NBFIX written as
a correction term differs from the same pair in `[ nonbond_params ]` by
the tail of $\Delta C_{12}$, $\nu(4\pi/V)N_AN_B\,\Delta C_{12}/(9r_c^9)$,
$3.3\times10^{-4}$ kcal/mol in `pair-dispersion.test`, to which they
agree to $2.4\times10^{-8}$ kcal/mol in the energy and $10^{-7}$ in the
virial.

**The shift and its estimate** (D210). Under
`POTENTIAL_SHIFT` each pair within $r_c$ has $u_\text{shift} = u - u(r_c)$,
so the energy lacks $\sum_{r_{ij}<r_c}u_{ij}(r_c) = N_\text{in}\,u(r_c)$ of
the unshifted one, and so do the quantities of `[free_energy]` and `observe`
under a plain cutoff (Section 6.8). The correction adds its mean at the
density of the tail. Around a particle the number of others within $r_c$ is
$\rho\int_{r<r_c}g\,dV = \rho\tfrac{4\pi}{3}r_c^3 + \rho\int_{r<r_c}(g-1)\,dV$,
and when $g\approx1$ beyond $r_c$ the last integral is the whole of
$\rho\int(g-1)\,dV = \rho k_BT\kappa_T - 1$, the compressibility sum rule
[[HansenMcDonald2013]](references.md#hansenmcdonald2013), which is close to
$-1$ for a liquid of low compressibility $\kappa_T$: the particle's own
excluded volume. In the convention of the tail ($\nu$ per pair), the
estimate is therefore

$$
E_\text{sh} = \nu\Big(\frac{4\pi r_c^3}{3V} - \frac1N\Big)\sum_{\{i,j\}}u_{ij}(r_c),
$$

of the $r^{-6}$ part alone for the topology's Lennard-Jones, as its tail,
where it is $E_\text{disp}\,(1 - V/(N\tfrac{4\pi}{3}r_c^3))$, and of the
whole $u(r_c)$ for a pair term. It changes no force, and so no virial: the
shell of pairs that a scaling carries across $r_c$, which under a plain
cutoff changes the truncated energy by $-3E_\text{disp}\,d\ln\mu$ above,
changes the shifted energy by nothing, and $E_\text{sh}$ changes instead.
It has two parts, $E_\text{sh} = c_1/V - c_2$: the first, $\nu\tfrac{4\pi
r_c^3}{3V}\sum u_{ij}(r_c)$, is $E_\text{disp}$ for the topology's
Lennard-Jones and follows the volume as the tail does, changing by
$-3E_\text{disp}\,d\ln\mu$, the same as the shell; the second,
$\tfrac{\nu}{N}\sum u_{ij}(r_c)$, the particle itself taken out of its
neighbors, does not depend on the volume. Under a barostat the first is
scaled by $V_0/V$ from the volume $V_0$ at which the constants were
computed, with the tail, and the second is added as it is (#224: both were
scaled, which left $c_2(1 - V_0/V)$ in the energy, the columns of
`observe`, the free-energy file, and the derivative of Section 3.6 once
the cell had changed). GROMACS counts the neighbors the same
way, with the particle left out, and gives the estimate no virial
(`DispCorr = EnerPres` with `vdw-modifier = Potential-shift`): on 60 + 60
Lennard-Jones particles with an NBFIX pair and on the 224 particles of
propane in water of `test/Driver/Inputs/gromacs`, the correction's
energy, $-3.472644$ and $-3.788929$ kcal/mol, its pressure, and its virial
equal those of GROMACS 2026.3 to their printed digits. Counting all
$\rho\tfrac{4\pi}{3}r_c^3$ instead would put $\tfrac N2\langle C_6\rangle/r_c^6$
more in the energy, 0.067 kcal/mol on the 120 particles. On the fluid of
Section 6.8 the mean number within $r_c$ of a particle, $132.6\pm0.3$,
agrees with $\rho\tfrac{4\pi}{3}r_c^3 - 1 = 133.0$ and not with $134.0$.

## 5.5 Particle mesh Ewald for the dispersion

The correction of Section 5.4 assumes that the density beyond the cutoff
is uniform, a pair distribution $g(r) = 1$. That fails where it matters
most for the dispersion: at an interface or across a membrane the density
along the normal is not uniform, and a correction from the mean density
misplaces the attraction between the layers, which changes surface
tensions and the area per lipid of bilayers
[[Wennberg2013]](references.md#wennberg2013). `lennard_jones = "PME"`
(D162) sums the dispersion over every pair and image instead, by the
Ewald sum for $1/r^6$ of [[Essmann1995]](references.md#essmann1995), so
that the pairs beyond the cutoff count at their actual distances.

**The splitting.** With $C_{6,ij} = c_ic_j$, the dispersion of the cell
and its images is split with

$$
\frac{1}{r^6} = \frac{\gamma(\beta r)}{r^6} + \frac{1 - \gamma(\beta r)}{r^6},
\qquad
\gamma(x) = e^{-x^2}\Big(1 + x^2 + \frac{x^4}{2}\Big),
$$

the first part short-ranged, the second smooth and finite at $r = 0$,
where it is $\beta^6/6$; $1 - \gamma(x) = P(3, x^2)$, the regularized
lower incomplete gamma function. (The paper writes $\gamma$ for this
share, since $g$ is the pair distribution.) The Fourier transform of the
smooth part, $\int e^{-2\pi i\mathbf m\cdot\mathbf r}\,(1 - \gamma(\beta
r))\,r^{-6}\,d^3r = \tfrac{\pi^{3/2}\beta^3}{3}F(b)$ with $b =
\pi\lvert\mathbf m\rvert/\beta$ and

$$
F(b) = (1 - 2b^2)\,e^{-b^2} + 2\sqrt\pi\,b^3\mathrm{erfc}(b),
\qquad F(0) = 1,
$$

gives the reciprocal sum

$$
E^\text{d}_\text{rec} = -\frac{\pi^{3/2}\beta^3}{6V}\sum_{\mathbf m} F\Big(\frac{\pi\lvert\mathbf m\rvert}{\beta}\Big)\,\lvert S_c(\mathbf m)\rvert^2,
\qquad S_c(\mathbf m) = \sum_j c_j e^{2\pi i\,\mathbf m\cdot\mathbf x_j},
$$

which, unlike the Coulomb sum, has a term at $\mathbf m = 0$,
$-\pi^{3/2}\beta^3(\sum_jc_j)^2/(6V)$: the mean-field attraction of a
uniform density, which Section 5.4 estimates from the cutoff outward.
The grid of Section 5.2 computes the sum with the coefficients $c_j$ in
place of the charges and the influence function $C^\text{d}(\mathbf m) =
-\pi^{3/2}\beta^3 F(b)/(3V)$; the spreading, the transforms, and the
gathering are those of the charges.

*Table 5.3. The terms of the dispersion under `lennard_jones = "PME"`.*

| Term | As implemented | Where it runs |
|---|---|---|
| $E^\text{d}_\text{dir}$ | $\sum_{i<j,\ r_{ij}<r_c}'\big[u_{ij}(r_{ij}) + c_ic_j(1 - \gamma(\beta r_{ij}))/r_{ij}^6 - s_{ij}\big]$, with $u_{ij}$ the pair's own Lennard-Jones and $s_{ij}$ the bracket at $r_c$ under `lennard_jones_modifier = "POTENTIAL_SHIFT"`, otherwise 0; the prime omits excluded pairs | The loop over pairs, with the Coulomb terms |
| $E^\text{d}_\text{excl}$ | $\sum_{(i,j)\ \text{excluded}} c_ic_j(1 - \gamma(\beta r_{ij}))/r_{ij}^6$, without a cutoff | A loop over the tuples of the excluded pairs |
| $E^\text{d}_\text{self}$ | $\frac{\beta^6}{12}\sum_i c_i^2$ | A constant of the host, independent of the volume |
| $E^\text{d}_\text{rec}$ | Above | `md.reciprocal` with `dispersion` |

**The coefficients.** The grid needs $C_{6,ij}$ to be a product: $c_i =
2\sqrt{\varepsilon_{aa}}\,\sigma_{aa}^3$ of the type $a$ of particle $i$
with itself, so that $c_ic_j = 4\sqrt{\varepsilon_{aa}\varepsilon_{bb}}\,
(\sigma_{aa}\sigma_{bb})^3$, the geometric rule for both parameters.
Lorentz–Berthelot force fields and pairs set apart (NBFIX) do not follow
it. The direct term of a pair within the cutoff therefore takes the
pair's own Lennard-Jones, $u_{ij}$ with its own $\sigma_{ij}$ and
$\varepsilon_{ij}$, and adds back what the grid takes there,
$c_ic_j(1 - \gamma)/r^6$: within the cutoff every pair has its own
potential, and beyond it the geometric $-c_ic_j/r^6$ less the share
$\gamma(\beta r) \le \gamma(\beta r_c)$ that no term holds, as Wennberg
et al. propose [[Wennberg2013]](references.md#wennberg2013) and OpenMM and
GROMACS do. The difference between the rules beyond the cutoff is not
corrected. The 1–4 pairs are among the excluded pairs, and their scaled
Lennard-Jones remains a term of its own.

**Parameters.** $\beta$ is given, or found by bisection, as in
Section 5.1, such that $\gamma(\beta r_c)$ equals a tolerance, $10^{-3}$
by default: the share of the dispersion at the cutoff that is left out
(GROMACS's `ewald-rtol-lj` is the same quantity); for $r_c = 8$ Å that is
$\beta = 4.189$ nm⁻¹. The grid has its own points and order, by default
from the same largest spacing, 1.2 Å. The correction of Section 5.4 is
off, and asking for it is an error; so is a switch of the
Lennard-Jones, which would take away within the cutoff what the grid
does not give back. A potential shift applies to the whole bracket of
$E^\text{d}_\text{dir}$.

**The excluded pairs.** At small $y = \beta^2r^2$, $1 - \gamma$ is a
difference of numbers near 1 that leaves $y^3/6$; for the pairs of a
molecule, 1 to 3 Å apart, f32 would keep three digits of it. Below
$y = 1$ the kernel takes the series

$$
1 - \gamma(\beta r) = e^{-y}y^3\sum_{k\ge0}\frac{y^k}{(k+3)!}
$$

to $k = 10$, whose terms are positive and whose remainder is below
$10^{-10}$ of the sum, and the closed form above $y = 1$.

**The virial.** As in Section 5.2, $\hat Q$ does not depend on the
strain, and $E^\text{d}_\mathbf m = h\,B\,C^\text{d}\lvert\hat Q\rvert^2$
depends on it through $1/V$ and through $b$, with $\partial
b/\partial\varepsilon_{ab} = -b\,m_am_b/m^2$. With $F'(b) = 6b\,(\sqrt\pi
\,b\mathrm{erfc}(b) - e^{-b^2})$ and $b^2/m^2 = \pi^2/\beta^2$,

$$
W^\text{d}_{ab} = \sum_{\mathbf m}\Big[E^\text{d}_\mathbf m\,\delta_{ab}
+ h\,B\,\lvert\hat Q\rvert^2\,\frac{\pi^{3/2}\beta^3}{3V}\,
\frac{6\pi^2}{\beta^2}\big(e^{-b^2} - \sqrt\pi\,b\mathrm{erfc}(b)\big)\,m_am_b\Big].
$$

The term $\mathbf m = 0$ contributes $E^\text{d}_0\,\delta_{ab}$, the
virial of a constant over the volume, and the self term none. The direct
and excluded terms are differentiated as every pair term is
(Section 3.3). $\mathrm{tr}\,\mathsf W$ of three OPC waters agrees
with $-dU/d\lambda$ to $2\times10^{-7}$.

**On a device.** The kernels of Table 5.2 run twice, once for each sum.
The influence function of the dispersion is not a product of a factor for
each axis, so its tables hold $m_a$, $m_a^2$, and $\lvert b_a\rvert^2$
alone (the first axis times the prefactor), and `scale` and `convolve`
compute $F(b)$ at each point, with one exponential and one complementary
error function, in the type of the grid. On JAC (23,558 particles,
$r_c$ = 8 Å, mixed precision, RTX 3090) a step takes 0.270 ms against
0.210 with the cutoff and the correction: the second grid of $54^3$
points, and the exponential in the direct term (the loop over pairs
takes 70 µs against 64). OpenMM 8.6.1 goes from 0.210 to 0.285 ms on the
same system and grids. Both sums may run on the second stream of D87, to
the same state in the deterministic mode.

**Accuracy.** The reciprocal sum of the dipeptide in water (1168
particles) in mixed precision is $-138.130538$ kcal/mol against
$-138.130465$ in double precision, $5\times10^{-7}$ of it. Section 9
compares the terms with OpenMM, GROMACS, and a direct Ewald sum.

## 5.6 Ewald summation with prolates

The Gaussian of Section 5.1 is one choice of a splitting. Any even kernel
$\chi$ on the line with $\int_0^\infty\chi = 1$ splits the Coulomb energy
in the same way, and `[pme] kernel = "PROLATE"` takes the one that
concentrates the most of itself in a given band limit, the prolate
spheroidal wave function of order zero [[Slepian1961]](references.md#slepian1961),
as both the splitting and the window of the spreading: Ewald summation with
prolates (ESP) [[Liang2026]](references.md#liang2026) (D266).

**The splitting.** With $\Phi(y) = \int_0^y\chi$ and $x = r/r_c$,

$$
\frac1r = \frac{1 - \Phi(r/r_c)}{r} + \frac{\Phi(r/r_c)}{r},
$$

and $\chi = \psi_0^c/C_0$ on $[-1, 1]$, 0 beyond, so that $\Phi = 1$ from
$x = 1$ on: the first part vanishes at the cutoff, up to the size of
$\psi_0^c(1) = \eta$, which sets $c$; the second is smooth. The Gaussian is
$\chi(x) = 2\sqrt{\alpha/\pi}\,e^{-\alpha x^2}$ with $\beta = \sqrt\alpha/r_c$,
for which $\Phi(y) = \mathrm{erf}(\beta r_c y)$: the terms of Table 5.1 follow
from $\chi$ as they follow from the Gaussian.

- **The direct and excluded pairs.** $f q_iq_j(1 - \Phi(r/r_c))/r$ within
  the cutoff and $-f q_iq_j\Phi(r/r_c)/r$ for an excluded pair; the force
  of the first is $f q_iq_j\big[(1-\Phi)/r^3 + \chi(r/r_c)/(r_cr^2)\big]$
  times $\mathbf d$, the derivative of $\Phi$ being $\chi$.
- **The self term.** The smooth part at $r \to 0$ is
  $\Phi(r/r_c)/r \to \chi(0)/r_c$, and each charge meets itself in the
  reciprocal sum once with a half: $E_\text{self} = -f\frac{\chi(0)}{2r_c}\sum_i q_i^2$;
  for the Gaussian, $\chi(0)/(2r_c) = \beta/\sqrt\pi$.
- **The reciprocal sum.** The transform of the smooth part,
  $\int e^{-2\pi i\mathbf m\cdot\mathbf r}\Phi(r/r_c)/r\,d^3r =
  \hat\chi(2\pi r_c\lvert\mathbf m\rvert)/(\pi m^2)$, with $\hat\chi$ the
  transform of $\chi$ as an even function on the line, halved so that
  $\hat\chi(0) = 1$ (the Coulomb kernel $1/(\pi m^2)$ at small $m$): this
  follows from $\Phi(r/r_c)/r = \int_0^{r/r_c}\chi(t)\,dt/r$ written as a
  superposition of shells. So $C(\mathbf m) = \frac{f}{\pi V}\hat\chi(2\pi
  r_c\lvert\mathbf m\rvert)/m^2$ in place of the Gaussian factor; for the
  Gaussian $\hat\chi(2\pi r_c m) = e^{-\pi^2m^2/\beta^2}$. For $\psi_0^c$,
  $\int_{-1}^1\psi_0^c(t)e^{icxt}dt = \lambda_0\psi_0^c(x)$, so
  $\hat\chi(k) = \lambda_0\psi_0^c(k/c)/(2C_0)$ for $k \le c$, and its
  value beyond, of the size $\eta$, is taken as 0, as the paper's code
  takes it.
- **The net charge.** The background removes the $m \to 0$ limit of the
  sum of a uniform charge, $\frac{fQ^2}{2\pi V}\lim(1 - \hat\chi(2\pi r_cm))/m^2$;
  with $\hat\chi(k) = 1 - k^2\langle x^2\rangle/2 + O(k^4)$,
  $\langle x^2\rangle = \int x^2\chi/\int\chi$ over $[-1, 1]$,
  $E_Q = -f\pi Q^2r_c^2\langle x^2\rangle/V$; for the Gaussian
  $\langle x^2\rangle = 1/(2\alpha)$ gives $-f\pi Q^2/(2V\beta^2)$.
- **The virial.** As in Section 5.2, only $1/V$ and the factor of
  $\mathbf m$ depend on the strain. With $\xi = 2\pi\lvert\mathbf m\rvert$
  and $g = d\ln\hat\chi/d\ln\xi$,
  $$
  W_{ab} = \sum_{\mathbf m\ne0}E_\mathbf m\Big[\delta_{ab} - (2 - g)\frac{m_am_b}{m^2}\Big],
  $$
  which for the Gaussian, $g = -2\pi^2m^2/\beta^2$, is the virial of
  Section 5.2. $g\hat\chi = (k/c)\lambda_0\psi_0^{c\,\prime}(k/c)/(2C_0)$
  at $k = r_c\xi$.

**The window.** The spreading takes $\phi_1(d) = \psi_0^{c_1}(2d/P) -
\psi_0^{c_1}(1)$ on $P$ points along each edge, $\lvert d\rvert \le P/2$ in
points of the grid, with its own bandwidth $c_1$, and the product with the
transform of the grid divides by the window's transform,
$B(\mathbf k) = \prod_a\hat\phi_1(2\pi k_a/K_a)^{-2}$ (paper, eq. 9), which
for the B-splines is $\prod_a\lvert b_a\rvert^2$. A particle at the scaled
coordinate $u$ adds to the points from $\lfloor u - h\rfloor - \lfloor
P/2\rfloor + 1$, $h = \tfrac12$ for an odd $P$, so that the points are those
within $P/2$ of $u$. The weights of each point, and their slopes in $u$,
are Chebyshev series in the fraction of the place, within $10^{-14}$ of
$\psi(0)$; the forces take the slopes of the window, so that $\mathbf F_i
= -\partial E_\text{rec}/\partial\mathbf x_i$ of the discrete sum as in
Section 5.2.

*Particles without a charge.* The window, like the B-splines, enters
$Q(\mathbf l)$ multiplied by $q_j$, and the force on particle $j$ is
$-q_j$ times the sum of $\phi$ against the slopes of its window: a
particle with $q_j = 0$ adds nothing to the grid and takes a force of zero.
The sums of the mesh of the prolate kernel therefore run over
$\mathcal J_q$ as those of the Gaussian do (D262), with the
same set, the same rule for the gathering on a device, and the same bits
in the deterministic mode as without it.

*Why the value at the edge is taken off.* The paper's window (its eq. 14)
is $\psi_0^{c_1}(2d/P)$, which is $\psi_0^{c_1}(1) \approx \eta/2$ at the
edge of its support, not 0. When a particle crosses a plane of the grid,
its first point drops out at $d = -P/2$ with that weight, and a new point
enters at $d = +P/2$ with the same weight: the charge on the grid, and with
it $E_\text{rec}$, jumps by a term of order $\eta\,q_i\phi$, while the
force, the derivative between the crossings, has no impulse for it. The
energy of a run then drifts as under an unshifted cutoff: on JAC in NVE,
mixed precision, at $\eta = 10^{-3}$ and 24³, by 75 kcal/mol/ns. B-splines
vanish at their edges, so the Gaussian kernel never had this. With the
constant taken off, $\phi_1$ is continuous on the line, $E_\text{rec}$ is a
continuous function of the positions whose gradient the forces are, and
$\hat\phi_1$, and with it $B$, follows from the same quadrature,
$$
\hat\phi_1(\kappa) = \frac P2\int_{-1}^1\big(\psi_0^{c_1}(t) - \psi_0^{c_1}(1)\big)\cos\frac{\kappa Pt}{2}\,dt
= \hat\phi_1^\text{paper}(\kappa) - 2\psi_0^{c_1}(1)\frac{\sin(\kappa P/2)}{\kappa}.
$$
The last term decays as $1/\kappa$ where the paper's window has the jump's
own $1/\kappa$ tail; the two cancel in leading order, and $\phi_1$, whose
first discontinuity is in its slope, has the faster decay $1/\kappa^2$.
The change costs 2% of $\Delta$ at the default and 12% at
$\eta = 10^{-3}$ (JAC: $1.02$ to $1.04\times10^{-5}$ at 50³ and $6.2$ to
$6.9\times10^{-4}$ at 24³), and over 2 ns the drift falls to 5.1
kcal/mol/ns at $10^{-3}$, the slopes of its halves 2.7 and 6.3 (the
Gaussian's unshifted direct sum at the same tolerance: 281) and to that of the Gaussian default, within the scatter of a
slope, at $10^{-5}$. This shift is MDIR's own: the paper truncates its window
without it, and we know of no source that takes the value at the edge off
in this way. The aliasing estimate below keeps the paper's window,
with which it was calibrated.

**$\psi_0^c$ itself.** The prolate differential operator
$-\frac{d}{dx}(1 - x^2)\frac{d}{dx} + c^2x^2$ commutes with the band-limited
transform and so has the same eigenfunctions; in the normalized Legendre
polynomials it is tridiagonal, coupling degree $k$ with $k \pm 2$, and
$\psi_0^c$ is the eigenvector of its smallest eigenvalue
[[Xiao2001]](references.md#xiao2001) [[Osipov2013]](references.md#osipov2013),
found on the host in f64 by bisection and inverse iteration. Normalized to
$\int\psi^2 = 1$, $\psi_0^c(1) = \eta$ gives the bandwidths of Table 2 of
the paper (9.5392, 12.024, and 14.471 at $10^{-3}$, $10^{-4}$, and
$10^{-5}$); $\psi$, $\lambda_0$, $C_0$, and $\hat\chi$ agree with the
eigenfunction of the integral operator by Gauss–Legendre in 40-digit
arithmetic to $1$–$4\times10^{-16}$.

**Parameters.** $\eta = 10^{-5}$ by default, which gives $c = 14.4712$;
$c_1 = c(\eta/2)$, as the paper's code takes it; $P = 6$; and the grid of
the paper's eq. 15, $n_f = \lceil cL/(\pi r_c)\rceil$ along each edge,
refined at one spacing for the three edges until its estimate of the
aliasing (eq. 10),
$$
E_A = 6\,\frac{\sum_\mathbf k w(\mathbf k)\lvert\hat\phi_1(2\pi(k_a + K_a)/K_a)/\hat\phi_1(2\pi k_a/K_a)\rvert}{\sum_\mathbf k w(\mathbf k)},
\qquad w = \hat\chi(2\pi r_c\lvert\mathbf m\rvert)/m^2
$$
over the band of $\hat\chi$, the largest of the three axes, is at most
$\eta/2$. The factor $\tfrac12$ is measured, not derived. Against a
Gaussian reference at $\mathrm{erfc}(\beta r_c) = 10^{-13}$, 0.33 Å, and
order 8 (which agrees with the prolate kernel at $\eta = 10^{-9}$ to
$1.3\times10^{-7}$), with $\Delta$ over the Coulomb forces of the topology,
its exclusions and 1-4 scaling included (the forces of the system less
those of the same system without charges): $\Delta$ of a fine grid, the
floor that the tails of $\chi$ and $\phi_1$ leave, is $0.6$ to $0.9\,\eta$;
$E_A$ lies 2.5 to 3 times below $\Delta$ near that floor; and with
$E_A \le \eta$ the grids of $P = 5$ and 7 fell at 2.7 to 2.9 times the
floor while $P = 6$ fell at 1.3 to 1.5. With $E_A \le \eta/2$ every
$\eta$ from $10^{-3}$ to $10^{-5}$ and $P$ from 5 to 8 lands within 1.3
times its floor on JAC and Cellulose, so that $\Delta \lesssim 1.2\,\eta$;
at $\eta = 10^{-6}$, 1.4 to 2.0 times ($\Delta \le 1.7\,\eta$). Where
twice the grid of eq. 15 still leaves $E_A$ above $\eta/2$, the window is
too short for the tolerance (with 8 points at $10^{-9}$, $E_A$ falls only
to $6.4\times10^{-10}$ on 500³), and the automatic grid is refused with
what to do. The same tolerance is thus a very different accuracy with the
two kernels: the Gaussian's $\mathrm{erfc}(\beta r_c) = 10^{-5}$ with its
grid of 1.2 Å gives $\Delta = 1.4\times10^{-3}$ on JAC and Cellulose, the
prolate kernel's $\eta = 10^{-5}$ gives $1.0$ to $1.2\times10^{-5}$. The two tolerances mean different things. The
Gaussian's truncates the direct sum alone, as pmemd's `dsum_tol` and
GROMACS's `ewald-rtol` do (both $10^{-5}$ by default), and leaves $\Delta$
to the mesh: B-splines of order 4 at about 1 Å in pmemd and MDIR and
1.2 Å in GROMACS give $\Delta \approx 10^{-3}$ at the standard settings of
all three (MDIR's default $1.4\times10^{-3}$, the Amber suite's
$7.9\times10^{-4}$ on Cellulose). $\eta$ with the grid rule sets $\Delta$
itself, so that the prolate default is about a hundred times the force
accuracy of the standard settings, not the same setting.
(Over the Coulomb forces of all pairs without exclusions, as the paper and
the earlier sweep of #334 measured it, the same errors read about 4.5 times
smaller, the bonded pairs inflating the norm.)

**The pair terms.** $1 - \Phi(x)$ and $\Phi(x)/x$, the latter computed as
$\int_0^1\chi(xt)\,dt$ with no cancellation at small $x$, are tables of
cells of polynomials in the place within a cell (Section 3.1, the tables of
the control file): 64 cells of 10 terms within $10^{-14}$ for kernels in
f64, 128 cells of 4 terms within $4\times10^{-10}$ for kernels in f32. The
excluded pairs take $\Phi(x)/(xr_c)$ within the cutoff and $1/r$ beyond it.

In the loop over pairs of a kernel in f32 (D280) the
direct sum is instead a function of $r^2$ alone, so that it becomes a
table of $r^2$ as the Gaussian's $\mathrm{erfc}(\beta r)/r$ does
(Section 7.2): no square root, no index of a cell, one load and three
fused multiply–adds a pair. Since $\Phi(1) = 1$,
$$
1 - \Phi(x) = \int_x^1 \chi(t)\,dt = (1 - x)\,\bar\chi(x),
\qquad
\bar\chi(x) = \int_0^1 \chi\big(x + (1 - x)\tau\big)\,d\tau ,
$$
the mean of $\chi$ over $[x, 1]$, a polynomial of the degree of the
series of $\psi_0^c$, which Gauss–Legendre quadrature in $\tau$ gives
without cancellation and which a Chebyshev series in $2x - 1$ holds to
$10^{-14}$ of its largest term (20, 23, and 27 terms at
$\eta = 10^{-3}$, $10^{-5}$, $10^{-9}$). The term of a pair is then
$f q_i q_j (1 - x)\bar\chi(x)/r$, a function of $r = \sqrt{s}$ that the
compiler outlines and tabulates in $s$; its derivative, the force, is
outlined with it. The factor $1 - x$ matters near the cutoff, where
$1 - \Phi(x) \approx \chi(1)(1 - x)$ is of the order of
$\eta(1 - x)$: the same function written as $1/r - \Phi(x)/(x r_c)$,
which is a polynomial in $x^2$ since $\chi$ is even, cancels there to
below the rounding of f64 relative to its value, and the energy's table
missed the test of Section 7.2 at every number of bits. Written with the
factor, the relative error of the function is that of $1 - x$ and of
$\bar\chi$.
On JAC ($r_c = 9$ Å) the force's table has $b = 7$ at $\eta = 10^{-3}$
and $10^{-4}$ and $b = 8$ at $10^{-5}$ (20 and 40 KB), the energy's
$b = 8$ and 9, against $b = 7$ for the Gaussian's at the same cutoff; the
cubics in f32 are within $2.3\times10^{-7}$ of the function, relative to
its largest value on an interval. The kernels of f64 keep the cells,
which take less than the series evaluated as itself. The forces move by
$3.4$ to $4.1\times10^{-7}$ of the RMS Coulomb force, and $\Delta$ in mixed
precision not at its third digit. On the CPU target (16 cores, mixed
precision, 9 Å) the loop over pairs then takes 0.98 to 1.02 times the
Gaussian's, from 1.5 to 1.85, and the step of the prolate default 0.96
to 1.03 times that of the fastest Gaussian order at $\Delta \approx
10^{-5}$ and 1.05 to 1.24 times at $10^{-4}$ and $10^{-3}$, where the
window of the spreading is what remains of the difference.

**On a device.** The kernels are generated from those of the dispersion
(Section 5.5) and the bricks of D108. The coefficients of the window are
converted once a sum into the type of the grid, term by term, and read
through the global (read-only) path rather than the constant path, so that
the lanes of a term read adjacent words: in a prototype, the same
coefficients in constant memory, read at addresses that differ across the
lanes of a warp, made the gathering 1.5 to 2.8 times slower for an odd
number of terms, which the code generated for it (twice the loads from the
constant bank for an odd number) and the timings point to; there were no
counters of the hardware to confirm the cause (PR #337, P0). The spreading and the gathering run a warp a particle;
lanes $0$ to $3P - 1$ evaluate each weight once and the others take them by
shuffles. The deterministic mode adds the grid in fixed point (D70).

**Accuracy.** On three OPC waters the Coulomb terms sum to within
$1.6\times10^{-6}$ of the Ewald sum over the wave vectors at the default;
the trace of the virial agrees with $-dU/d\lambda$ to $2.2\times10^{-6}$,
its diagonal with $-dU/d\varepsilon_{aa}$ to $6.6\times10^{-6}$, and all
nine components of $\partial U/\partial\boldsymbol\varepsilon$ in a sheared
rhombic dodecahedron with central differences of the energy to
$1.5\times10^{-8}$ in double precision (Section 3.6); in a rhombic
dodecahedron the default is within $1.0\times10^{-8}$ of the Gaussian
kernel at a tight setting. $\partial H/\partial\lambda$ of a decoupled
ethanol agrees with central differences of the energies of the states
beside it to $2.9\times10^{-5}$ kcal/mol, within the tolerance of the
Gaussian's test, and the derivative in the charges to $7.6\times10^{-11}$
relative in double precision. On JAC, $\Delta = 1.04\times10^{-5}$ at the default (50³) on the
CPU and on a GPU in double; mixed precision adds about $1.0\times10^{-4}$
with either kernel ($\Delta = 1.02\times10^{-4}$ for the prolate default,
the Gaussian of order 6 at $1.1\times10^{-5}$, and order 8 at
$1.1\times10^{-5}$ alike), so that below $10^{-4}$ the accuracy of a run
in mixed precision is that of the precision, not of the kernel. In NVE
over 2 ns the energy of JAC drifts by $-0.06$ kcal/mol/ns at the default
(the slopes of its halves 0.87 and 0.29) against $-0.01$ (0.13, 0.86) for
the Gaussian default; in NPT over 1 ns its volume is $234{,}301 \pm 113$
Å³ against $234{,}470 \pm 101$, 1.1 combined standard errors apart.

**Cost.** ESP was built for many processors, where the smaller grid saves
communication: the transposes of a distributed transform move data in
proportion to the points of the grid, and at the same $\Delta$ the prolate
grid has 6 to 7 times fewer points than the Gaussian of order 6 at
$10^{-5}$ and 10 to 12 times fewer at $10^{-4}$; its spreading reaches
$P - 1$ layers beyond a domain on each side, 5 for $P = 6$, as many as
order 6 and two more than order 4. On one device the smaller grid saves the
transform, a small part of the step, and the spreading of $P^3$ points
costs more. MDIR's whole step in mixed precision (JAC, Cellulose, STMV;
an RTX 4090 and an RTX PRO 6000, each comparison within one job on one
device; `main` at 0a336ff9, with tiled spreading where its rule takes it,
Section 5.3, D282) takes 1.17 to 1.44 times as long with the prolate kernel
at $\Delta \approx 10^{-3}$, the tier of the standard settings of pmemd,
GROMACS, and MDIR, as with the Gaussian default (order 4); 0.94 to 1.15
times as long at $\Delta \approx 10^{-4}$ as order 6; and 0.84 to 1.02
times at $10^{-5}$ as the faster of orders 6 and 8, faster on Cellulose and
STMV (the table, with the grids, is in `docs/pme.md`, Section 7). The
Gaussian kernel stays the default. The tiles serve both kernels: with them
the prolate default took 0.83 to 0.87 times the step without tiles on
Factor IX, Cellulose, and STMV (RTX 4090), its spreading 72, 209, and
540 µs a step against 137, 585, and 1640.

**Selectable continuity at the direct cutoff (D440).**
For a compact splitting density write $\chi(x)=\sum_{j=0}^{N_b-1}a_jP_{2j}(x)$
on $[-1,1]$. Parseval's identity expresses the fraction of Fourier power
inside $[-c,c]$ as $a^T A a/(a^T G a)$. Integrating the Fourier phase over
this band gives
$A_{ij}=\int_{-1}^1\int_{-1}^1 P_{2i}(x)\sin(c(x-y))P_{2j}(y)/(\pi(x-y))\,dx\,dy$,
with diagonal kernel limit $c/\pi$. Orthogonality gives
$G_{ij}=2\delta_{ij}/(4i+1)$. The value, slope and curvature of
$P_\ell$ at one give column $j$ of the constraint matrix for $k=3$,
$(1,\ell(\ell+1)/2,(\ell-1)\ell(\ell+1)(\ell+2)/8)^T$, where
$\ell=2j$. Take the first $k$ rows. For a basis $Z$ of the resulting $(N_b-k)$-dimensional null space, the leading
generalized eigenvector of $(Z^TAZ,Z^TGZ)$ maximizes concentration in
that space. Lift it by $Z$ and normalize its integral on $[0,1]$ to one.

Inside the cutoff, $r\phi(r)=1-\Phi(r/r_c)$. Differentiating $k$ times
gives $r\phi^{(k)}+k\phi^{(k-1)}=-\chi^{(k-1)}(r/r_c)/r_c^k$.
Normalization sets $\phi(r_c^-)=0$. Applying the identity successively
up to the requested order shows that the endpoint constraints match the
corresponding derivatives to the exterior zero. Since the density is even
of degree $2N_b-2$, $\Phi(x)/x$ is exactly a degree-$(N_b-1)$ polynomial in $2x^2-1$.
For eight terms the pair region evaluates the polynomial by Horner's rule
in $1-x^2$ with the factor $(1-x)^{k+1}$ extracted from the direct
potential. Differentiation then preserves the cutoff zeros. Other basis
sizes use the Chebyshev recurrence. The reciprocal calculation uses the cosine transform
of this density. The default assignment for positive continuity is a four-point B-spline.
Its deconvolution corrects the spline assignment while the radial factor
retains the cosine transform of the constrained density. For either window the
five-pass FFT applies this same diagonal product in the X pass
(D445). At fixed fractional sites a cell strain changes
the inverse volume and the wave vector $\mathbf m$, and nothing else: the
charge power and the window deconvolution, a product over the axes of the
squared transform of the window at the integer index $k_a/K_a$, do not
depend on the cell and have no strain derivative. Write
$m=\lvert\mathbf m\rvert$, evaluate $\hat\chi$ at $2\pi r_c m$, and let
$E_\mathbf m$ be the mode energy with its Hermitian weight, so that
$E_\mathbf m/\hat\chi$ (the charge power, $1/V$, $1/m^2$ and the
deconvolution) contains no $\hat\chi$. With $\partial V/\partial\varepsilon_{ab}
= V\delta_{ab}$, $\partial m^2/\partial\varepsilon_{ab} = -2m_am_b$ and
$\mathsf W = -\partial E/\partial\varepsilon$,

$$
W_{ab} = \sum_{\mathbf m\neq 0}\Big[E_\mathbf m\delta_{ab}
- \frac{E_\mathbf m}{\hat\chi}\Big(2\hat\chi - \frac{d\hat\chi}{d\log m}\Big)\frac{m_am_b}{m^2}\Big],
\qquad
\mathrm{tr}\,\mathsf W = \sum_{\mathbf m\neq0}\Big[E_\mathbf m
+ \frac{E_\mathbf m}{\hat\chi}\,\frac{d\hat\chi}{d\log m}\Big].
$$

With $\hat\chi = e^{-\pi^2m^2/\beta^2}$, $d\hat\chi/d\log m =
-2\pi^2m^2\hat\chi/\beta^2$ and this is the Gaussian tensor of Section 5.2.
The X pass accumulates $E_\mathbf m$ and the second term from the charge
power directly, so zeros of the spectrum need no division. Force-only steps
need only the scaled coefficient for the inverse transform. On meshes
outside the axis plan, cuFFT uses the same product in a separate kernel.

**The grid of the B-spline window (D444).** The
estimate $E_A$ of the prolate window covers neither this window nor the
constrained density, whose transform the reciprocal sum takes at every
wave vector. Without a rule of its own the automatic grid stayed at the
spacing of eq. 15, and $\Delta$ stayed at 1.7 to 3.6 × 10⁻³ for every
$\eta$ (#985). The estimate below follows the derivation of the influence
function optimal for the forces (Section 5.2), with the B-spline of order
$n$ and the factor $\prod_a\hat U^{-2}(k_a/K_a)$ that this window takes.

Let $\mathcal G(\mathbf m) = \hat\chi(2\pi r_c\lvert\mathbf m\rvert)/m^2$, the
reciprocal kernel $C(\mathbf m)$ of Section 5.6 without $f/\pi V$, and let
$\varrho_\mathbf J(\mathbf k) = \prod_a\hat U(\nu_a/K_a)/\hat U(k_a/K_a)
= \prod_a(-1)^{J_an}\big(k_a/(k_a + J_aK_a)\big)^n$ be the ratio of the
window's transforms at alias $\mathbf J$ and at the point itself, so that
$\varrho_\mathbf 0 = 1$. The sign $(-1)^{J_an}$, from
$\sin(\pi k_a/K_a + \pi J_a) = (-1)^{J_a}\sin(\pi k_a/K_a)$, is $+1$ at
the even orders and drops in any case: only $\varrho_\mathbf J^2$ enters
$Q$ below. Poisson summation writes the transform of the
spread charges at $\mathbf k$ as $\sum_\mathbf J\hat U(\boldsymbol\nu)
S(\tilde{\mathbf m}_\mathbf J)$, with $S$ the structure factor of the
charges. The forces are the gradient of the mesh energy, so the force that
charge $j$ exerts on charge $i$ is a sum over $\mathbf k$, $\mathbf J$
(from $i$) and $\mathbf J'$ (from $j$) of
$\mathcal G(\tilde{\mathbf m}_\mathbf 0)\varrho_\mathbf J\varrho_{\mathbf J'}
\,2\pi i\tilde{\mathbf m}_\mathbf J\,e^{2\pi i(\tilde{\mathbf m}_\mathbf J\cdot
\mathbf x_i - \tilde{\mathbf m}_{\mathbf J'}\cdot\mathbf x_j)}$. Hold the
separation $\mathbf r = \mathbf x_i - \mathbf x_j$ fixed and average over
the place of the pair in a cell of the grid. A term with $\mathbf J =
\mathbf J'$ depends on $\mathbf r$ alone: it is the mean force, whose
transform at $\tilde{\mathbf m}_\mathbf J$ is
$\varrho_\mathbf J^2\mathcal G(\tilde{\mathbf m}_\mathbf 0)$ in place of
$\mathcal G(\tilde{\mathbf m}_\mathbf J)$. A term with $\mathbf J \ne
\mathbf J'$ carries the phase $e^{2\pi i(\tilde{\mathbf m}_\mathbf J -
\tilde{\mathbf m}_{\mathbf J'})\cdot\mathbf x_i}$ on top. Its wave vector
$(\mathbf J - \mathbf J')\odot\mathbf K\oslash\mathbf L$ is one of the
reciprocal lattice of the grid, so its mean over a cell of the grid is
zero, and two such terms of different $\mathbf J - \mathbf J'$ are
orthogonal there. Parseval's identity
over $\mathbf r$ then gives the mean-square error of the pair force,
integrated over the separation, [[HockneyEastwood1988]](references.md#hockneyeastwood1988)
[[Ballenegger2012]](references.md#ballenegger2012):

$$
Q = \sum_\mathbf k\Big[\sum_{\mathbf J\ne\mathbf 0}
\big(\varrho_\mathbf J^2\mathcal G(\tilde{\mathbf m}_\mathbf 0) - \mathcal G(\tilde{\mathbf m}_\mathbf J)\big)^2
\tilde m_\mathbf J^2
+ \mathcal G(\tilde{\mathbf m}_\mathbf 0)^2\sum_{\mathbf J\ne\mathbf J'}
\varrho_\mathbf J^2\varrho_{\mathbf J'}^2\tilde m_\mathbf J^2\Big],
\qquad
R = \sum_\mathbf k\sum_\mathbf J\mathcal G(\tilde{\mathbf m}_\mathbf J)^2\tilde m_\mathbf J^2 ,
$$

where $R$ is the same integral of the exact reciprocal pair force. The
first sum vanishes at $\mathbf J = \mathbf 0$, where the factor
$\hat U^{-2}$ restores the mean force exactly. It holds the force of the
wave vectors beyond the grid, which the mesh replaces by
$\varrho_\mathbf J^2\mathcal G(\tilde{\mathbf m}_\mathbf 0)$. Near the
Nyquist point the mirror alias has $\varrho \to 1$ and nearly the same
$\mathcal G$, so that most of that force is kept. The second sum holds the
fluctuations. Its terms with $\mathbf J' = \mathbf 0$, the gradient at an
alias times the charges at $\mathbf k$, dominate: along an axis with
$J_a \ne 0$, $\varrho^2\tilde m^2 \approx k_a^{2n}(J_aK_a)^{2-2n}/L_a^2$,
which at a fixed wave vector falls as $h^{2n-2}$, $h$ the spacing.
The estimate is

$$
E_B = \sqrt{Q/R},
$$

the expected error of the reciprocal force between two charges at
uncorrelated places, relative to that force. In a cell of edges $L_a$,
$\tilde m_{a,J} = (k_a + J_aK_a)/L_a$; a tilted cell takes the lengths of
its vectors, as $E_A$ does. The builder sums $\lvert J_a\rvert \le 1$ over
$0 \le k_a \le K_a/2$, since the summand is even in each $k_a$ when $J_a$
changes sign; $\lvert J_a\rvert \le 2$ changes $E_B$ by 0.3 to 0.6% (JAC,
$c$ = 9.5392, 24³ to 120³). $\hat\chi$ is the one the kernels take: the transform
of the constrained density in full (its Hermite table below $k = 512$ and
its endpoint expansion beyond), or, for the prolate density with this
window, $\lambda_0\psi_0^c(k/c)/(2C_0)$ within the band and 0 beyond. The
sum is checked against a NumPy sum over the whole grid with its own
density and quadrature to $10^{-6}$ (`test/Driver/prolate-function.test`).
On 1200 charges $\pm1$ at uncorrelated places in a cube of 40 Å
($r_c$ = 9 Å, $c$ = 9.5392 and 14.471, one to three times the grid of eq.
15), the error of the reciprocal force, measured against a grid six times
that of eq. 15, is 1.10 to 1.19 times $E_B$. The excess falls as the
charges in the same cube grow in number: 1.68 to 1.70 for 300 and 1.07 for
4800 ($c$ = 14.471). That is the trend of the force of a charge on itself
through the mesh, which $Q$, an average over pairs, leaves out, as the
average of Section 5.2 does; its share falls with the number density
(`spline_grid.py uncorrelated` measures it).

The charges of a molecular system are correlated. The charges of a
neutral molecule cancel at small wave vectors, which shrinks the dominant
fluctuations, the gradient at an alias times the charges at the point
$\mathbf k$ itself. $\Delta$ is also measured against the Coulomb forces of
the topology rather than the reciprocal forces. Over grids of one to three
times eq. 15 (TIP3P water of 9,989 atoms, JAC, Factor IX, Cellulose; $\eta$
from $10^{-3}$ to $10^{-5}$), $\Delta/E_B$ ranges from 0.2 to 1.7. As the
grid is refined it grows at $c = 9.5392$, where the tail
$\propto\chi''(1)/k^3$ of $\hat\chi$ makes the force beyond the grid a
larger part of the error, and falls at $c = 14.471$.

The automatic grid is the coarsest at one spacing for the three edges,
between that of eq. 15 and eight times finer, whose $E_B$ is at most
$\eta$. For the prolate density with this window the bound is $\eta/2$,
since the cut of $\hat\chi$ at the band leaves the floor of 0.6 to
$0.9\,\eta$ that $E_A$'s bound also allows for. The grid is found by
bisection in the spacing, with each size the smallest even 7-smooth number
at or above $L_a/h$, as for every automatic grid. A bound not met at
eight times the grid of eq. 15 is refused with what to do. The estimate is
recorded for every grid of this window, given or chosen. The log gives it
with the bound and the source of the grid. The manifest records it as
`aliasing_estimate`, with `aliasing_bound` and `grid_source`.

| System ($r_c$) | $\eta$ | Eq. 15: grid, $\Delta$ | Automatic: grid, $E_B$, $\Delta$ | $\Delta/\eta$ |
|---|---|---|---|---|
| TIP3P 9,989 atoms (9 Å) | $10^{-3}$ | 16³, 2.05e-3 | 30³, 1.0e-3, 6.57e-4 | 0.66 |
| | $10^{-4}$ | 20³, 2.34e-3 | 70³, 9.1e-5, 3.12e-5 | 0.31 |
| | $10^{-5}$ | 24³, 1.68e-3 | 144 × 150 × 144, 1.0e-5, 2.70e-6 | 0.27 |
| JAC (8 Å) | $10^{-3}$ | 24³, 2.81e-3 | 48³, 7.7e-4, 6.63e-4 | 0.66 |
| | $10^{-4}$ | 30³, 3.31e-3 | 108³, 7.9e-5, 3.06e-5 | 0.31 |
| | $10^{-5}$ | 36³, 2.18e-3 | 216³, 9.8e-6, 3.16e-6 | 0.32 |
| Factor IX (8 Å) | $10^{-3}$ | 54 × 32 × 30, 2.90e-3 | 98 × 60 × 56, 9.6e-4, 7.54e-4 | 0.75 |
| | $10^{-4}$ | 70 × 40 × 40, 3.17e-3 | 224 × 140 × 126, 9.4e-5, 3.84e-5 | 0.38 |
| | $10^{-5}$ | 84 × 48 × 48, 2.00e-3 | 480 × 288 × 270, 9.8e-6, 3.26e-6 | 0.33 |
| Cellulose (8 Å) | $10^{-3}$ | 100 × 48 × 48, 2.96e-3 | 180 × 90 × 84, 9.7e-4, 7.74e-4 | 0.77 |
| | $10^{-4}$ | 126 × 60 × 60, 3.60e-3 | 420 × 196 × 192, 9.8e-5, 4.14e-5 | 0.41 |
| | $10^{-5}$ | 150 × 72 × 72, 2.17e-3 | 882 × 420 × 420, 9.8e-6, 3.40e-6 | 0.34 |

Continuity 2, eight terms, $c$ from $\eta$ (`spline_grid.py make`, `run`,
`report`). $\Delta$ is over the Coulomb
forces of the topology (a copy of it with every other term set to zero),
on a GPU in double precision, against MDIR's Gaussian kernel in double
precision at $\mathrm{erfc}(\beta r_c) = 10^{-10}$, order 8, and 0.5 Å.
That reference agrees with OpenMM's PME in double precision at an Ewald
tolerance of $10^{-6}$ to 1.7 to $2.1\times10^{-6}$ on the water, JAC and
Cellulose; on Factor IX the two differ by $2.8\times10^{-5}$, the error of
OpenMM's setting there, which every grid finer than about 2.5 times eq. 15
reached as a floor against it. The CPU in double gives the same $\Delta$
to $10^{-10}$ of its value. Mixed precision changes $\Delta$ by less than
$1.5\times10^{-7}$ on the GPU and $1.0\times10^{-6}$ on the CPU at
$10^{-3}$ and $10^{-4}$. At $10^{-5}$ it raises $\Delta$ by 0.1 to
$1.4\times10^{-6}$ on the GPU ($\Delta/\eta$ up to 0.46) and by 1.1 to
$5.8\times10^{-6}$ on the CPU ($\Delta/\eta$ up to 0.91), the rounding of
binary32 rather than the grid. For the prolate density with the B-spline
window ($\eta/2$): JAC at $10^{-3}$, 54³, $\Delta = 5.30\times10^{-4}$, and
at $10^{-4}$, 126³, $5.53\times10^{-5}$; the water at $10^{-3}$, 36 × 40
× 36, $4.66\times10^{-4}$, and at $10^{-4}$, 84 × 90 × 84,
$4.89\times10^{-5}$. The prolate window's automatic grid is unchanged
(JAC at the default: 50³, $\Delta = 1.05\times10^{-5}$).

The bound holds for $c$ from $\eta$. With an explicit `bandwidth` below
$c(\eta)$ the grid is finer relative to eq. 15, where $\Delta/E_B$ grows at
small $c$. On JAC, `bandwidth = 9.5392` with $\eta = 10^{-4}$ takes 108³
with $E_B = 9.2\times10^{-5}$, and $\Delta = 1.69\times10^{-4}$. With
`bandwidth` alone the default $\eta = 10^{-5}$ is the bound, which that
$c$ does not reach on eight times the grid of eq. 15 ($2.2\times10^{-5}$ at
192³), so the run is refused. On the same grids $\Delta/E_B$ depends on the
density as well (JAC, $c$ = 9.5392, 120³): 1.14 for continuity 3 and eight
terms, 1.85 for continuity 2 and eight terms, 2.4 for continuity 2 and 40
terms, whose larger $\chi''(1)$ makes the tail of $\hat\chi$ longer. The
table is for continuity 2 and eight terms, the defaults.

The bound errs to the safe side by a factor that grows as $\eta$ falls.
At $\eta = 10^{-4}$ JAC reaches $\Delta = 7.7\times10^{-5}$ on 80³, 0.41
times the points of the automatic 108³. The default $\eta = 10^{-5}$ makes
the grid of Cellulose 156 million points. A bound fitted to $\Delta$
rather than to $E_B$ would need the charge correlations of the system,
which the builder does not model.

The u-series gives a different smooth decomposition using Gaussians
[[Predescu2020]](references.md#predescu2020).

### Distributed electrostatic PME (D[distribute-pme])

In a fixed periodic cell the reciprocal electrostatic energy is the
quadratic form $U=\tfrac12\langle\mathcal F Sq,G\mathcal F Sq\rangle_\mathrm H$ on the half-spectrum. Here
$S_{ji}$ is the product of the three assignment weights at mesh point
$j$ for charge $q_i$. Differentiation with respect to the charge grid
gives the potential $\mathcal F^\dagger G\mathcal F Sq$. Differentiation with respect to particle
position gives $\mathbf F_i=-q_i\sum_j (\mathcal F^\dagger G\mathcal F Sq)_j\nabla_i S_{ji}$.
The inverse transform in this convention is unnormalized. The
strain derivative at fixed fractional coordinates differentiates the
volume and wave vectors in $G$, giving the mode virial of Section 5.
The direct potential and excluded-pair correction use the same splitting
density as $G$. Particle halo messages are posted before processing
rank-local copies. In the transpose, each force row whose contributions
are all rank-local can be summed while peer messages are pending. The
other rows wait for the corresponding buffers and sum in the original
halo order.

Partition the columns of $S$ by particle owner. Each local assignment
extends over the window support across domain boundaries. Summing the
local contributions at each mesh owner reconstructs $Sq$. Returning the
potential along the transpose of this exchange supplies all terms in the
force sum, including for constraint-group members outside their owner's
geometric domain. The smallest cyclic interval containing all stencil
starts on each axis, extended by the assignment support, gives a
contiguous domain subgrid. Intersecting its periodic images with each
real pencil determines both the charge message and the return message.
Their values travel in contiguous runs along $z$. A single copy of the
weights and their position derivatives serves spreading and gathering.

The real grid begins with divisions $(P_x,P_y,1)$. After transforming
complete real $z$ lines, the first transpose divides the half-spectrum
as $(P_x,1,P_y)$ for the $y$ transform. The next gives $(1,P_x,P_y)$
for the $x$ transform. Each message contains the intersection of a
source and a destination box. This partitions every coefficient exactly
once even for unequal pencil widths. Multiplying by $G$ in this layout
avoids a third forward transpose. Interior $z$ frequencies have
multiplicity two in the quadratic form. Zero and an even grid's Nyquist
plane have multiplicity one. In double precision the inverse reverses the two transposes and three
transforms. The mixed inverse redistributes the spectrum to $y$ pencils
first, then transforms along $y$, $x$ and $z$. These transforms commute
in exact arithmetic. The ordinary CPU path rounds after each axis in
this order, so exchanging the inverse axes changes the rounded potential.

A completed mixed transform line stores each component rounded to binary32,
as does the influence multiplication before the inverse transform. A pencil
transpose therefore sends two four-byte components per complex coefficient.
Widening them on receipt recovers the same inputs to the next binary64 line
transform. A double-precision pencil sends sixteen bytes per coefficient.

Both precisions use the charge representation of ordinary CPU PME.
Each stencil multiplies the scaled charge $2^{40}q$ by the three
weights in axis order, rounding each product in the selected precision.
Rounding the last product to the nearest even integer quantizes each
contribution once at $2^{-40}$ e. A particle domain accumulates these
signed words and sends one 64-bit word per overlap point.
Integer summation at the owner bounds the point's quantization error by
half a unit per contributing stencil entry, independently of the
message order. Its checked final range is $[-2^{23},2^{23})$ e.
The deterministic reciprocal energy and virial quantize each mode at
$2^{-32}$ in native observable units before integer reduction. The
self term depends only on the squared charge norm, and the neutralizing
background on the squared total charge and inverse volume. A single
evaluation in canonical charge order at setup supplies every rank.

For Factor IX we compared a Gaussian mesh of $120 \times 70 \times 70$
with a $90 \times 50 \times 50$ mesh using `kernel="PROLATE"`,
`continuity=2`, `basis_terms=8`, and `window="BSPLINE"` with order four.
Against a refined order-eight reference, the root mean square force
component errors at the same coordinates were 0.901 and 0.916
kJ mol⁻¹ nm⁻¹, respectively. Over four nodes the smaller mesh reduced
transpose traffic from 14,515,200 to 5,612,288 bytes per step and overlap
traffic from 13,451,520 to 5,888,340 bytes per step. These counts include
messages between ranks on the same node. The corresponding two-run mean
step times were 174.3 and 157.5 ms. They include direct interactions and
particle migration as well as the measured mesh work.

For Cellulose the corresponding fourth-order grids were
$224 \times 108 \times 108$ and $160 \times 80 \times 80$, with force
errors of 0.798 and 0.772 kJ mol⁻¹ nm⁻¹. At four nodes the smaller grid
reduced the transpose from 58.54 to 23.09 MB per step and the overlap
exchange from 48.61 to 21.00 MB per step (decimal MB).

The CPU pencil transform assigns complete lines to workers, so each line
undergoes the same sequence of operations for any team size. For the
reciprocal energy and virial, each spectral plane accumulates its own
subtotal and the rank adds the planes in order. In deterministic mode each
mode contributes a rounded word before that sum. A change of pencil
layout can therefore regroup these words without changing their total
(D[distribute-cpu-threads]).

In the distributed CPU spread, a team marks occupied grid indices in
block-private storage, combines the marks by grid index, and translates
particle stencil starts into the compact footprint. A second team counts
and scatters particles by starting plane and computes the output planes.
The prefix scan visits blocks in particle order, so changing the team size
preserves the incident-particle order within each plane.

A midpoint force kernel updates the two endpoints of each accepted pair.
When the force algebra permits reordering, contiguous chunks of the
interleaved center rows each sum their endpoint contributions into a
private local field. Each destination then sums the fields in chunk order.
This preserves the force exchange of the pair kernel and moves synchronization
out of its inner loop. Scratch storage scales with the number of local
owned and ghost rows times the bounded number of chunks.

For the real-space midpoint traversal, interval classification amortizes
the domain test over steps that share a neighbor matrix. The lower bound
on midpoint displacement uses the lower coordinate of the center and the
upper coordinate of its neighbor, with both periodic translations fixed.
The upper bound reverses these endpoint choices. Subtracting half the
upper displacement from the lower center coordinate bounds the midpoint
from below. Reversing the choices bounds it from above. Only intervals
that cross a cell or image boundary need a new exact decision as the
particles move within their coordinate bounds.

At a reporting step, energy, force, and virial kernels on the same
topology relation use the same assignment of tuples to midpoint owners
and the same local row indices. These tables depend on the relation,
coordinates, and halo. Computing a new observable at that configuration
requires its own force-law arithmetic but no second exchange to locate
the same members.

In the tuple kernel, if each absolute displacement component is less
than one quarter of the corresponding cell edge, the rounded quotient
plus one half has floor zero. The raw displacement can then enter the
bonded coordinate calculation directly. Other displacements use the
full periodic reduction.

The final step of a reporting interval can use the same reference positions
and candidate matrix as the preceding plain steps. With thermostat
subperiods, the reporting step selects the nearest compatible epoch
in its interval. Both sites test the
maximum displacement against half the skin before reuse. The scope of
their shared cache fixes the cell, constraint relations, and halo geometry.
The exclusion projection refers to the same immutable topology version
at both sites.

A double-precision check compared every selected row with the exact
midpoint filter at the same coordinates during eight 2 fs steps. The
stable inside and outside classes covered 70.4% of candidates for JAC,
74.3% for Factor IX, and 79.8% for Cellulose. All selected neighbor
indices agreed in order. Summing the largest of eight equal row slices
at each evaluation and dividing by the sum of the ideal slice sizes gave
the following ratios. These counts measure the distribution of selected
neighbors across slices.

| Midpoint row order | JAC | Factor IX | Cellulose |
| --- | ---: | ---: | ---: |
| Contiguous | 3.16 | 2.40 | 1.74 |
| Interleaved runs | 1.17 | 1.12 | 1.05 |

For midpoint topology routing, a tuple of arity $a$ whose member image
translations lie in $\{-1,0,1\}^3$ can travel in $2+a$ integer words.
The first two words identify the input tuple and destination domain.
Each member word names an owned row or encodes a ghost image. The tuple
index supplies the ghost's particle identity at the receiver. If a
translation exceeds this range, the exchange uses $2+4a$ words per
tuple and preserves all three full-width image components.

For fixed box length, grid and periodic image, the cell classification
of a finite Cartesian midpoint is monotone. The two binary64 thresholds
at which it enters and leaves a domain therefore preserve the original
rounded division at both faces. Tests of interval endpoints and individual
midpoints use the same thresholds throughout a matrix selection.

The constraint-group reporting sums can read the same full positions
and velocities for several relations. When they reference the same
immutable field value in one block, the first such use gathers its
identity intervals. Subsequent sums reuse that complete view.

A scalar component of a sharded particle observable previously required
one broadcast per rank. An all-gather delivers the same rank-ordered
sequence in one collective. Its floating and checked integer folds keep
the original addition order on every rank.

Successive constraint projections can use the same owned mass field on
a retained layout. Its native-to-spatial permutation takes place outside
the step loop when the field and layout are invariant. Within a step,
equal field and layout operands also share the resulting owned rows.

The exclusion directory partitions keys by contiguous intervals of the
smaller particle identity. For each new halo, the requester sends its
sorted local identities in interval order. Each reply is sorted, so
concatenating the replies supplies the binary-search table directly.
The table can include an absent second endpoint without changing a
candidate comparison.

For each disjoint constraint set, the correction from another set
vanishes at all its members. Applying this identity before distributing
the tuple kernels lets the projections share input fields. In the
Cellulose mixed-precision driver the number of emitted identity-to-owned
shard transfers fell from 44 to 28. The order in which the driver adds
the corrections to the trajectory remains the same.

On one node the distributed Cellulose PME spread and gather took 4.01
and 2.47 ms per mixed step, respectively, versus 3.75 and 1.26 ms in
double precision. The original mixed stencil repeatedly multiplied in
binary64 and converted the result. The mixed stencil now uses binary32
products on rounded inputs, including the three directional derivatives
of each interpolated grid point. Integer charge accumulation and the
order of the gradient sum are preserved.

The per-group kinetic and force observations need the masses and the
member velocities or forces. Each group already has an owner and an
ordered list of member rows. Evaluating these observations there removes
six replicated tuple sums and three complete vector-field assemblies
per Cellulose observation. The three assembled fields occupied 29.42 MB
per recipient before accounting for its locally owned interval.

In a Cellulose snapshot, 73% of the candidate neighbors had a provably
stable midpoint owner. The floating pair loop places these neighbors
first in each row and buffers them to $r_c + s_\text{in}$, where
$s_\text{in}$ defaults to $s/4$. A candidate rebuild refreshes the prefix.
Between rebuilds the default test refreshes when any explicit row moves
farther than $s_\text{in}/2$ since the last refresh. With
`MDIR_DIST_PRUNE_INNER_SKIN` set, the test refreshes when a conservative
bound on $\max_{i\ne j}(\lVert\mathbf x_i-\mathbf x_i^p\rVert +
\lVert\mathbf x_j-\mathbf x_j^p\rVert)$ exceeds $s_\text{in}$.
The triangle inequality bounds the decrease in separation of any two
distinct rows by this sum, including rows for periodic images with equal
displacements. Under either refresh rule, each midpoint component moves
by at most $(\lvert \Delta x_i \rvert + \lvert \Delta x_j \rvert)/2
\le s_\text{in}/2$ between refreshes. With
`MDIR_DIST_MIDPOINT_RECLASSIFY` enabled, this bound lets the filter
classify more midpoint owners at each refresh and reserve per-call
midpoint tests for neighbors that can still cross a face. A direct
comparison of stable-prefix buffering with an unpruned selection across
sixteen JAC steps checked the active pairs at every evaluation, including
steps on which the prefix was refreshed.

The disjoint constraint projections produce additive corrections on a
retained group layout. When the other operand of a vector addition
already has the same owned rows, the floating-point driver adds the two
vectors there. A chain of corrections therefore transfers its sum back
to identity order once, after the last correction needed by its consumer.

The mesh uses unwrapped positions, while a particle halo uses cell
images. When both request one position field on the same layout, a
single identity-to-spatial exchange supplies the unwrapped rows.
Each owner produces the halo coordinates locally. A group projection
can also wrap an owned correction result before its next solve.

For bonded tuples, the geometry directory sends one reply for each
distinct requested site. The worker resolves a tuple's member slots
against the local directory and those replies as it assigns the
midpoint. This removes the expanded coordinate and ownership array
formerly written for every member occurrence.

A constraint observation may request a correction that a preceding solver
has already produced on its group layout. If the requested view has the
same floating field type and layout, the driver forwards those owned rows.
The native collection is necessary only when another consumer reads the
correction in identity order.

For distributed mixed pair electrostatics, the precision pass rounds
pair-only charge fields when it copies them from spatial transport.
This removes four packed double-to-float conversion sites from the
Cellulose force kernel. The compiled kernel retains the same 62 packed
binary32 multiply sites and the same binary64 image subtractions.

The distributed neighbor filter bounds midpoint motion at the coordinate
extrema. During a rebuild it reads particle identities in a contiguous
row-indexed array and classifies pairs using a 72-byte `MidpointBounds`
record that stores coordinate bounds and image shifts. The affine
expression contains each coordinate once.
A margin of 32 machine epsilons times the largest coordinate or image-shift
magnitude (with a lower bound of one) covers roundoff in the original
midpoint arithmetic. If that magnitude exceeds one sixteenth of the
largest finite binary64 number, the filter checks current coordinates.
In a paired Cellulose measurement this reduced mixed step time by
2.52 ms and double step time by 2.98 ms. Rebuild time per call fell
from 47.1 to 43.7 ms for Cellulose mixed, from 47.0 to 43.7 ms for
Cellulose double, and from 104.9 to 99.0 ms for STMV mixed. Calls without
rebuilds stayed at 7.8 ms for Cellulose and 15.5 ms for STMV.

The five bonded relations can request the same particle from the identity
directory. Sharing their requests reduced the Cellulose coordinate reply
from 29.82 to 18.43 MB per step in a one-node trace. Across the same
eight-step measurement window, each rank made 48 tuple-schedule record
exchanges, down from 80. That run still routed rows for each relation.

Distributed MPI CPU runs reuse bonded tuple schedules by default. The
domain and member rows for tuple $t$ persist while the relation,
directory ownership, and owned and halo rows are unchanged. Each ghost
row keeps the identity of member $j'_{t,k}$ and receives its current
coordinate at the stored periodic translation. The kernel takes
minimum-image displacements at those coordinates. The reach and skin
bound the halo construction and renewal.
Every row used by the schedule stays present until renewal. All ranks
agree on reuse before omitting the routing exchange. The first collective
schedule miss populates the topology coordinate directory for the force
evaluation. If all schedules are reused, there is no directory exchange.
Each fixed-point evaluation constructs a new halo and routes its
schedules. Setting `MDIR_DIST_REUSE_TUPLE_SCHEDULES=0` on any rank
restores routing on every call and eager directory population for all
ranks.

On one EPYC 7543 node with 16 MPI ranks, four threads per rank, and 16
domains, reuse with deferred directory population reduced the mean of
two interleaved repeats from 95.57 to 89.52 ms/step for mixed-precision
Cellulose and from 216.25 to 202.14 ms/step for mixed-precision STMV.
Cellulose double went from 126.52 to 123.55 ms/step, with repeat ranges
that touch. Relative to an ordinary run with one rank and 64 threads,
the distributed step-time ratios went from 1.720 to 1.611 for Cellulose
mixed, from 1.932 to 1.806 for STMV mixed, and from 0.824 to 0.805 for
Cellulose double. Over steps 49–96, the mixed-precision bonded schedule
clock per rank fell from 0.52 to 0.29 s for Cellulose and from 1.10 to
0.65 s for STMV.

The candidate and selected neighbor matrices use the maximum occupied
raw row as their initial stride. A Cellulose snapshot needed at most 431
entries in a raw row with capacity 896. In a paired one-node mixed run,
sizing the two derived matrices by occupancy reduced mean step time
from 122.79 to 120.14 ms. Raw neighbor order and force order are preserved.

The constraint solve accesses complete disjoint groups. With one domain
per rank, a retained constraint layout can put each group on the native
owner of its first member. Only groups spanning native identity intervals
then require communication to repartition their fields. In a Cellulose
trace the remote native-to-owned traffic fell from 47.14 to 8.57 MB per
step and owned-to-native traffic from 26.78 to 8.57 MB per step. The
pair traversal and PME keep their spatial ownership.

A real pencil spans the z dimension. When pencils tile the x/y face of
each particle domain exactly, ranks at successive z positions can own
pencils in that face. The Cellulose single-node decomposition then keeps
the full mesh interior on its particle owner, up from one quarter. For
STMV two particle domains share the same face and the local fraction
rises from one quarter to one half. Stencil halos still cross faces.
In paired mixed-precision runs the off-rank mesh overlap payload per
step fell from 60.52 to 10.90 MB for Cellulose and from 166.77 to
118.83 MB for STMV. Mean PME time per rank fell from 18.53 to 16.06 ms
and from 50.09 to 46.02 ms, respectively.

Mixed interpolation stages the last-axis potential window in stencil
order across the periodic boundary. The three derivative products for
each point can then be computed in SIMD lanes. Each gradient component
adds the rounded products in stencil order with a binary32 accumulator
and widens the finished sum for the force calculation.

For mixed Gaussian PME, the influence factor separates into three
one-dimensional factors and the inverse squared wave number. The rank
evaluates each axis factor once per local index, then multiplies the
rounded factors and the complex spectrum in binary32. Squared spectrum
magnitudes and virial terms retain the original binary64 arithmetic.

In MPI CPU PME, row and column all-to-alls handle adjacent pencil
transposes [Jung2019Scaling]. Only ranks in the corresponding pencil
group can have intersecting source and destination boxes. The mixed
inverse uses the full mesh communicator for its direct two-coordinate
transpose. The intersections and transform order continue to define
the same discrete electrostatic operator.
D[distribute-pencil-collectives].

An explicit rank split assigns fewer particle domains than MPI ranks
and gives all remaining ranks to the reciprocal mesh [Hess2008].
Charge and potential still transfer across the full communicator.
Only the owners of reciprocal pencils perform the transforms and
influence operation.
D[distribute-pme-rank-groups].

When the compiler schedules independent local midpoint forces after
charge exchange, the particle ranks evaluate those forces while the
reciprocal ranks perform the FFTs and convolution. The shared
transport joins the two paths for the potential exchange and reduces
reciprocal observables in rank order (D[distribute-pme-pair-overlap]).

In the discrete mesh quadratic form, applying the influence to the
complex charge coefficients supplies the potential used by the force
gather. Forming the half-spectrum power is required for the energy inner
product and the virial derivative. When neither observable has a
consumer, the compiler requests the influence multiplication alone and
omits the observable reduction. An energy-only consumer requests the
scalar inner product. A virial consumer retains the complete ordered
fold (D[distribute-pme-observable-uses]).
