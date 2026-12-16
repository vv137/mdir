# 6. Dynamics

A step is a program of the `dyn` dialect that the driver writes for the
run (Section 3.1): kicks, drifts, the constraints and their projections,
the placement of virtual sites, and one evaluation of the forces at its
end. Couplings to a bath act between steps, at the end of a *period* of
$N_T$ steps. A minimization replaces the step by one of steepest descent
(Section 6.7). Every derivation below is of what the generated code
computes; $h = \Delta t/2$.

Planned, not implemented: the couplings, which the driver now writes
into the schedule of the run as sums, calls of the host, and loops over
the particles, are to become ops of `dyn` that lower to the same
operations, so that the step program states which global sums a coupling
takes and what state of the host it changes, with no change of the
numbers below (D326, [dynamics.md](../dynamics.md), Section 2.2). The ops
of the thermostats, of the removal of the motion of the center of mass,
and of the barostat exist, with a pass that expands them to the text the
driver writes; the driver does not write them yet.

## 6.1 Integrators

**Velocity Verlet** [[Swope1982]](references.md#swope1982) with constraints, as written by
`emitPrograms` in `lib/Driver/BuilderDynamics.cpp`:

$$
\begin{aligned}
\mathbf u &= \mathbf v_n + h\,\mathbf a_n, &
\mathbf x' &= \mathbf x_n + \Delta t\,\mathbf u, &
\mathbf x_{n+1} &= \mathcal C(\mathbf x'; \mathbf x_n),\\
\mathbf v_{n+\frac12} &= \mathbf u + (\mathbf x_{n+1} - \mathbf x')/\Delta t, &
\mathbf a_{n+1} &= \mathbf F(\mathbf x_{n+1})/m, &
\mathbf v_{n+1} &= \mathcal P_{\mathbf x_{n+1}}\big(\mathbf v_{n+\frac12} + h\,\mathbf a_{n+1}\big),
\end{aligned}
$$

where $\mathcal C$ solves the constraints on the positions from the
unconstrained $\mathbf x'$, with the old configuration giving the
directions of the corrections (Section 6.2), and $\mathcal P_\mathbf x$
projects the velocities onto the tangent space of the constraints at
$\mathbf x$ (RATTLE, [[Andersen1983]](references.md#andersen1983)). The term
$(\mathbf x_{n+1} - \mathbf x')/\Delta t$ gives the velocity the change
of the positions that the constraints made, so the velocity of the half
step is consistent with the drift. Inside the step the order is: drift;
the rigid waters; each set of SHAKE; the correction of the velocities;
the placement of the virtual sites; the evaluation, with the spreading of
the forces of the sites and the restraints; the half kick; and the
projection, waters first. A particle without mass is a virtual site:
`dyn.kick` leaves it alone.

**The constraints in one frame.** The step is RATTLE
[[Andersen1983]](references.md#andersen1983). Its first half is the kick,
the drift, the solver $\mathcal C$ of the positions, and the correction
$(\mathbf x_{n+1} - \mathbf x')/\Delta t$ of the velocities; its second
half is the kick and the projection $\mathcal P_{\mathbf x_{n+1}}$. The
two parts are solved by different methods:

| Part | Method | Precision |
|---|---|---|
| $\mathcal C$, groups of SHAKE (bonds of hydrogen) | M-SHAKE [[Krautler2001]](references.md#krautler2001): Newton's method on the bonds of a group, six iterations, elimination of at most 3 × 3 (Section 6.2) | every mode |
| $\mathcal C$, a group of one bond, `analytic_bonds = true` | the near root of the quadratic, M-SHAKE where it is not accepted (D128) | every mode |
| $\mathcal C$, rigid waters | SETTLE [[Miyamoto1992]](references.md#miyamoto1992) in closed form; M-SHAKE on O–H₁, O–H₂, H₁–H₂ below double precision (D112) | SETTLE in double, M-SHAKE in mixed and single |
| $\mathcal P$, every group | one direct linear solve per group: elimination for a group of SHAKE, Cramer's rule for a water's 3 × 3 (Section 6.2, "Velocities") | the kernel's type |
| The test of the constraints (D278) | the lengths that $\mathcal C$ gives, in its kernel (Section 6.2) | as $\mathcal C$ |

Not used: SHAKE by sweeps over the bonds
[[Ryckaert1977]](references.md#ryckaert1977), unstable at 4 fs with
repartitioned hydrogens (Section 12); the iteration over the bonds by which
RATTLE solves its velocities [[Andersen1983]](references.md#andersen1983),
whose fixed point is the direct solve below; a closed form of SETTLE for
the velocities; and LINCS [[Hess1997]](references.md#hess1997), which MDIR
does not implement. The same $\mathcal P$, in `buildShakeVelocities` and
`buildSettleVelocities` of `lib/Driver/ConstraintIR.cpp`, is applied by

| Where | What is projected |
|---|---|
| velocity Verlet, at the end of a step | $\mathbf v_{n+\frac12} + h\mathbf a_{n+1}$ at $\mathbf x_{n+1}$ |
| leapfrog (D76, below) | $\mathbf v_{n-\frac12} + h\mathbf a_n$ at $\mathbf x_n$ in the drift $\mathbf u'$: in every step under Langevin dynamics or a scaled cell, otherwise for the virial alone |
| leapfrog after barostat coupling (D393, below) | $\mathbf v_\mathrm{coupled} - h\mathbf a_n$ at $\mathbf x_n$ |
| Langevin dynamics, g-BAOAB (D265, Section 6.3) | the velocities after B, A, and O |
| minimization (D73, Section 6.7); the virial of the constraints at the start (Section 6.2) | $\mathbf F/m$ at $\mathbf x$ |

and drawn velocities are projected at $\mathbf x_0$ by the same equations
on the host, in f64 (`constrainVelocities` of `lib/Driver/System.cpp`).

**The projection $\mathcal P_{\mathbf x}$.** Let the $N'$ particles with
mass carry the velocities $\mathbf v \in \mathbb R^{3N'}$, with the mass
matrix $\mathsf M = \mathrm{diag}(m_1\mathsf 1_3, \dots, m_{N'}\mathsf
1_3)$, the inner product $\langle\mathbf u, \mathbf w\rangle_{\mathsf M} =
\mathbf u^\mathsf T\mathsf M\mathbf w$, and its norm, so that $K =
\tfrac12\lVert\mathbf v\rVert_{\mathsf M}^2$. A virtual site is a function
of the positions, not a degree of freedom, and has no velocity; the
members of every group have positive masses, which `validateTopology`
(`lib/Driver/Validation.cpp`) requires of every group of SETTLE and SHAKE.
The constraints are $\chi_k(\mathbf x) = \lVert\mathbf r_k\rVert^2 -
d_k^2 = 0$ for the bonds $k = (a, b)$, $\mathbf r_k = \mathbf x_b -
\mathbf x_a$ taken in the image of the group, and $\mathsf G =
\partial\boldsymbol\chi/\partial\mathbf x$ is their Jacobian, whose row
$k$, $\nabla\chi_k^\mathsf T$, is $2\mathbf r_k^\mathsf T$ at $b$,
$-2\mathbf r_k^\mathsf T$ at $a$, and zero elsewhere. Along a motion
$\dot\chi_k = \nabla\chi_k\cdot\mathbf v = 2\mathbf r_k\cdot(\mathbf v_b
- \mathbf v_a)$, so the velocities that keep every constraint are the
tangent space $\ker\mathsf G$. The projection takes the velocity
$\mathbf v'$ of $\ker\mathsf G$ nearest to $\mathbf v$ in the metric of
the masses:

$$
\min_{\mathbf v'}\ \tfrac12\lVert\mathbf v' - \mathbf v\rVert_{\mathsf M}^2
\quad\text{subject to}\quad \mathsf G\mathbf v' = 0 .
$$

The objective is strictly convex and the set is linear, so the minimizer
is unique and is the stationary point of $\tfrac12\lVert\mathbf v' -
\mathbf v\rVert_{\mathsf M}^2 - \boldsymbol\tau^\mathsf T\mathsf
G\mathbf v'$ [[NocedalWright2006]](references.md#nocedalwright2006):
$\mathsf M(\mathbf v' - \mathbf v) = \mathsf G^\mathsf T\boldsymbol\tau$.
The change of the momenta is a sum of impulses $\tau_k\nabla\chi_k$ along
the gradients of the constraints. Putting $\mathbf v' = \mathbf v +
\mathsf M^{-1}\mathsf G^\mathsf T\boldsymbol\tau$ into $\mathsf
G\mathbf v' = 0$ gives $\boldsymbol\tau = -(\mathsf G\mathsf
M^{-1}\mathsf G^\mathsf T)^{-1}\mathsf G\mathbf v$, so

$$
\mathcal P_{\mathbf x} = \mathsf 1 - \mathsf M^{-1}\mathsf G^\mathsf T\big(\mathsf G\mathsf M^{-1}\mathsf G^\mathsf T\big)^{-1}\mathsf G,
\qquad \mathsf G = \mathsf G(\mathbf x).
$$

Its properties, with $\mathcal P = \mathcal P_{\mathbf x}$:

- (a) *Tangency.* $\mathsf G\mathcal P\mathbf v = \mathsf G\mathbf v -
  \mathsf G\mathbf v = 0$: every constrained distance has zero rate of
  change, $\mathbf e_k\cdot(\mathbf v'_b - \mathbf v'_a) = 0$ with
  $\mathbf e_k = \mathbf r_k/\lVert\mathbf r_k\rVert$.
- (b) *An $\mathsf M$-orthogonal projection.* If $\mathsf G\mathbf w = 0$
  then $\mathcal P\mathbf w = \mathbf w$; with (a), $\mathcal P^2 =
  \mathcal P$. $\mathsf M\mathcal P = \mathsf M - \mathsf G^\mathsf
  T(\mathsf G\mathsf M^{-1}\mathsf G^\mathsf T)^{-1}\mathsf G$ is
  symmetric, so $\langle\mathbf u, \mathcal P\mathbf w\rangle_{\mathsf M} =
  \langle\mathcal P\mathbf u, \mathbf w\rangle_{\mathsf M}$: the range
  $\ker\mathsf G$ and the removed part, in the range of $\mathsf
  M^{-1}\mathsf G^\mathsf T$, are orthogonal in $\langle\cdot,
  \cdot\rangle_{\mathsf M}$, since $\langle\mathbf u, \mathsf
  M^{-1}\mathsf G^\mathsf T\boldsymbol\tau\rangle_{\mathsf M} = (\mathsf
  G\mathbf u)^\mathsf T\boldsymbol\tau = 0$ for $\mathbf u \in
  \ker\mathsf G$. $\mathcal P^\mathsf T = \mathsf 1 - \mathsf G^\mathsf
  T(\mathsf G\mathsf M^{-1}\mathsf G^\mathsf T)^{-1}\mathsf G\mathsf
  M^{-1}$ differs from $\mathcal P$ unless the members of each group have
  equal masses: the projection is not orthogonal in the Euclidean sense.
- (c) *The kinetic energy does not grow.* By (b), $\mathbf v = \mathcal
  P\mathbf v + (\mathsf 1 - \mathcal P)\mathbf v$ is a sum of two
  $\mathsf M$-orthogonal parts, so $\tfrac12\lVert\mathbf
  v\rVert_{\mathsf M}^2 = \tfrac12\lVert\mathcal P\mathbf
  v\rVert_{\mathsf M}^2 + \tfrac12\lVert(\mathsf 1 - \mathcal P)\mathbf
  v\rVert_{\mathsf M}^2 \ge \tfrac12\lVert\mathcal P\mathbf
  v\rVert_{\mathsf M}^2$. Equality holds if and only if $(\mathsf 1 -
  \mathcal P)\mathbf v = 0$, that is, since $\mathsf G^\mathsf T$ is
  injective under (e), if and only if $\mathsf G\mathbf v = 0$: the
  projection removes exactly the kinetic energy of the motion along the
  constraints, which $N_f$ (Section 6.2) does not count.
- (d) *Momentum.* The change of the momenta, $\mathsf G^\mathsf
  T\boldsymbol\tau = \sum_k\tau_k\nabla\chi_k$, gives each bond
  $+2\tau_k\mathbf r_k$ at $b$ and $-2\tau_k\mathbf r_k$ at $a$: the total
  momentum does not change, nor does the angular momentum about any
  origin, $\sum_i\mathbf x_i\times\Delta\mathbf p_i = \sum_k 2\tau_k\,
  \mathbf r_k\times\mathbf r_k = 0$, the members being taken in one image.
- (e) *A well-posed solve.* $\mathsf G\mathsf M^{-1}\mathsf G^\mathsf T =
  (\mathsf G\mathsf M^{-1/2})(\mathsf G\mathsf M^{-1/2})^\mathsf T$ is a
  Gram matrix, symmetric, with $\boldsymbol\tau^\mathsf T\mathsf G\mathsf
  M^{-1}\mathsf G^\mathsf T\boldsymbol\tau = \lVert\mathsf
  M^{-1/2}\mathsf G^\mathsf T\boldsymbol\tau\rVert^2$, which is zero only
  if $\mathsf G^\mathsf T\boldsymbol\tau = 0$: it is positive definite if
  and only if the gradients $\nabla\chi_k$ are linearly independent. In a
  group of SHAKE the row of hydrogen $k$ is the only one nonzero at that
  hydrogen, so the rows are independent at any geometry with bonds of
  nonzero length. In a water, with the bonds O→H₁, O→H₂, H₁→H₂, the
  combination $\mathsf G^\mathsf T\boldsymbol\tau$ is
  $-2(\tau_0\mathbf r_0 + \tau_1\mathbf r_1)$ at O, which forces
  $\tau_0 = \tau_1 = 0$ unless $\mathbf r_0 \parallel \mathbf r_1$, and
  then $-2\tau_2\mathbf r_2$ at H₁, which forces $\tau_2 = 0$. If the
  three atoms are collinear, each row is a multiple of one unit vector at
  the three atoms with coefficients that add to zero, a space of dimension
  2, and the rows are dependent. The rows are thus dependent if and only
  if the atoms are collinear, where the determinant of Cramer's rule is
  zero. The lengths of a water satisfy $d_\text{HH} <
  2d_\text{OH}$ (`validateTopology`), so a water whose lengths pass the
  test of D278 is a triangle away from collinear, and the solve that
  follows is well posed; the same test keeps the lengths by which the
  kernel divides away from zero. A set that fails the test stops the run
  at that step (Section 6.2), whatever its projection gave.
- (f) *Per group, direct.* $(\mathsf G\mathsf M^{-1}\mathsf G^\mathsf
  T)_{kl} = \nabla\chi_k^\mathsf T\mathsf M^{-1}\nabla\chi_l$ is zero
  unless bonds $k$ and $l$ share a particle. The groups are disjoint
  (Section 6.2), so the matrix is block diagonal, $\mathcal P$ is the
  product of the projections of the groups, which act on disjoint
  velocities and commute, and the order of the sets in the step does not
  change it. $\mathcal P$ depends only on the row space of $\mathsf G$: for
  an invertible diagonal $\mathsf D$, $\mathsf D\mathsf G$ gives
  $\mathsf G^\mathsf T\mathsf D(\mathsf D\mathsf G\mathsf M^{-1}\mathsf
  G^\mathsf T\mathsf D)^{-1}\mathsf D\mathsf G = \mathsf G^\mathsf
  T(\mathsf G\mathsf M^{-1}\mathsf G^\mathsf T)^{-1}\mathsf G$. With
  $\mathsf D = \mathrm{diag}\big(1/(2\lVert\mathbf r_k\rVert)\big)$ the rows are
  $\pm\mathbf e_k$, and $A_{kl} = \sum_i(\pm\mathbf e_k)\cdot(\pm\mathbf
  e_l)/m_i$ over the particles $i$ the bonds share, the sign $+$ where $i$
  is the same end of both. For a group of SHAKE the bonds share only atom
  0, the same end of each: $A_{ij} = \delta_{ij}/m_j + \mathbf
  e_i\cdot\mathbf e_j/m_0$, the right side $-\mathbf e_i\cdot(\mathbf v_i -
  \mathbf v_0)$, and the change $\mathsf M^{-1}(\mathsf D\mathsf G)^\mathsf
  T\boldsymbol\tau$ is $\tau_j\mathbf e_j/m_j$ at hydrogen $j$ and
  $-\sum_j\tau_j\mathbf e_j/m_0$ at atom 0, the system of Section 6.2. For
  a water, O is the first end of O→H₁ and O→H₂, H₁ the second end of O→H₁
  and the first of H₁→H₂, and H₂ the second end of O→H₂ and H₁→H₂: the
  diagonal $1/m_\text{O} + 1/m_\text{H}$ (twice) and $2/m_\text{H}$ and the
  off-diagonal $\mathbf e_0\cdot\mathbf e_1/m_\text{O}$, $-\mathbf
  e_0\cdot\mathbf e_2/m_\text{H}$, $\mathbf e_1\cdot\mathbf e_2/m_\text{H}$
  of Section 6.2. Each block is at most 3 × 3 and positive definite by
  (e), so elimination without pivoting, whose pivots are ratios of leading
  principal minors, and Cramer's rule are defined; both are a fixed,
  finite sequence of operations, with no iteration and no test of
  convergence, and give $\mathcal P$ to the rounding of the kernel.

**Proposition.** Every use of $\mathcal P$ in the table above computes
$\mathcal P_{\mathbf x}$ of the formula, at the stated $\mathbf x$, group
by group, by the direct solves of (f); it is linear in the velocities and
depends on $\mathbf x$ only through the unit vectors $\mathbf e_k$ and the
masses. The kernels compute in the type of the kernels of the mode, f64 in
double and f32 in mixed and single precision, on displacements taken in
f64 (D75, D110) and velocities and masses converted at the entry of the
kernel; they yield the change $\Delta\mathbf v$, which is added to the
velocities in their stored type (f64 in mixed precision, Section 7.1), as
the solvers of the positions carry their changes (Section 7.3).
Below double precision (a) therefore holds to the rounding of f32
relative to the velocities within a group, not to that of the stored
velocities.

The solver $\mathcal C$ is a different map. It moves the positions along
the gradients of the old configuration, $\mathbf x_{n+1} = \mathbf x' +
\tfrac12\mathsf M^{-1}\mathsf G(\mathbf x_n)^\mathsf T\boldsymbol\lambda$,
the moves $\pm\lambda_l\mathbf s_l/m$ of Section 6.2, with
$\boldsymbol\lambda$ the root of the nonlinear equations
$\chi_k(\mathbf x_{n+1}) = 0$ (M-SHAKE iterates to it, SETTLE gives it in
closed form [[Miyamoto1992]](references.md#miyamoto1992)): it is not linear in $\mathbf x'$, and not
the $\mathsf M$-orthogonal projection onto the surface, whose
corrections would be along the gradients at the new point. Linearized,
for $\mathbf x' = \mathbf x_n + \boldsymbol\delta$ with $\mathbf x_n$ on
the surface, $\mathsf G(\mathbf x_n)(\boldsymbol\delta + \mathsf
M^{-1}\mathsf G(\mathbf x_n)^\mathsf T\boldsymbol\lambda/2) = O(\lVert
\boldsymbol\delta\rVert^2)$ gives $\mathbf x_{n+1} - \mathbf x_n =
\mathcal P_{\mathbf x_n}\boldsymbol\delta + O(\lVert\boldsymbol
\delta\rVert^2)$: to first order $\mathcal C$ is the projection of the
displacement at the old positions, which is why a tangent step of the
minimization is moved only to second order (Section 6.7). The correction
$(\mathbf x_{n+1} - \mathbf x')/\Delta t$ lies along $\mathsf
M^{-1}\mathsf G(\mathbf x_n)^\mathsf T$, so $\mathbf v_{n+\frac12}$ is
the velocity that takes $\mathbf x_n$ onto the surface in one drift, the
first half of RATTLE; the second half is the linear map $\mathcal
P_{\mathbf x_{n+1}}$.

A site is placed from an owner $o$ and two atoms $j$ and $k$,
$\mathbf x_s = \mathbf x_o + \mathbf p(\mathbf d_j, \mathbf d_k)$ with
$\mathbf d_j = \mathbf x_j - \mathbf x_o$: a linear combination, or
for Amber's extra point a distance along the bisector of the two bonds.
The energy is $U(\mathbf x, \mathbf x_s(\mathbf x))$, so the force
$\mathbf f$ on the site moves to its atoms by the transpose of the
derivative of the placement, $J^\mathsf T\mathbf f$ with $J = \partial
\mathbf x_s/\partial \mathbf x$, the gradient of
$\sum_s \mathbf f_s\cdot\mathbf x_s(\mathbf x)$ at a fixed $\mathbf f$.
The owner takes $\mathbf f$ whole, the transpose of the translation,
and the three atoms the gradient of $\sum_s \mathbf f_s\cdot\mathbf p_s$.
By default the program writes that transpose out. With
`MDIR_SITE_SPREAD=derived` it writes $\sum_s \mathbf f_s\cdot\mathbf p_s$
as a potential of the positions and takes its forces from
`md-differentiate`: the declared transpose of the sum over the sites and
the reverse derivative of the placement (D298, Section 3.3).
Force matching differentiates the spread forces once more, in the
positions along a tangent $\dot{\mathbf x}$ (Section 3.6). Besides
$J^\mathsf T$ applied to the change of $\mathbf f$, that derivative has
the gradient in $\mathbf x$ of $\dot{\mathbf x}\cdot J^\mathsf T\mathbf f$
at a fixed $\mathbf f$. This is the second derivative of
$\sum_s \mathbf f_s\cdot\mathbf x_s(\mathbf x)$ applied to
$\dot{\mathbf x}$, and by its symmetry it equals the derivative of
$J^\mathsf T\mathbf f$ along $\dot{\mathbf x}$ at a fixed $\mathbf f$.
It vanishes for a linear site, whose $J$ is constant. For Amber's extra
point the program forms it by the product rule from the derivatives of
the unit vectors of the bonds and of their bisector
(D387).
The virial changes by $\sum_k (\mathbf x_k - \mathbf x_s)\otimes\mathbf F_k$
over the forces $\mathbf F_k$ moved to the atoms, which the derived form
takes as the virial of those forces, negated, less
$\sum_s\mathbf p_s\otimes\mathbf f_s$; for a site linear in its atoms it is
zero, and the written form leaves it out. The two forms agree to the
rounding, and the derived one is about 1% slower in a step that needs the
virial.

**Rigid groups.** Where a constraint fixes the distance $d_{ab}$ of every
pair of the atoms with mass of a molecule, its frame, two configurations
that satisfy the constraints are congruent, and the molecule moves as a
rigid body (D403). A linear site is a combination
$\mathbf x_s = \sum_a w_{a}\mathbf x_a$ of the frame with constant
weights that sum to 1 on any frame. The bisector site is one on a rigid
frame only: there $\lVert\mathbf d_j\rVert = d_{oj}$ and
$\lVert\mathbf d_k\rVert = d_{ok}$, and the law of cosines gives
$d_{oj}d_{ok}\lVert\mathbf d_j/d_{oj} + \mathbf d_k/d_{ok}\rVert^2 =
(d_{oj} + d_{ok})^2 - d_{jk}^2 \equiv Q$, so that
$w_j = a\sqrt{d_{ok}/d_{oj}}/\sqrt Q$,
$w_k = a\sqrt{d_{oj}/d_{ok}}/\sqrt Q$, and $w_o = 1 - w_j - w_k$, which
for a water with two equal bonds $d$ is $a/(2\sqrt{d^2 - d_{jk}^2/4})$.
The weights are constants of the molecule's kind; with the lengths held
to a relative tolerance, the combination and the bisector differ by $a$
times that tolerance and a factor of order one. `mdir check` reports the kinds of rigid groups of a system
and their weights, found from the constraints and the sites alone; the
step places every site by its own form.

**Leapfrog** [[HockneyEastwood1988]](references.md#hockneyeastwood1988) stores $\mathbf v_{n-\frac12}$; its
plain step is $\mathbf u = \mathbf v_{n-\frac12} + \Delta t\,\mathbf a_n$
followed by the same drift, constraint, and correction, with no second
kick. Velocity Verlet drifts instead with
$\mathbf u' = \mathcal P_{\mathbf x_n}(\mathbf v_{n-\frac12} + h\mathbf
a_n) + h\mathbf a_n$, the projected velocity of time $n$ kicked again.
The two differ by $\mathbf v_\parallel = (1 - \mathcal P_{\mathbf
x_n})(\mathbf v_{n-\frac12} + h\mathbf a_n)$, along the directions in
which the constraints move the particles back, so both drifts are brought
to the same $\mathbf x_{n+1}$ and the corrected velocities are the same:
the two integrators give the same trajectory to rounding
(`test/Driver/leapfrog-constraints.test` compares their logs to $10^{-7}$,
D76). A step that needs the virial of the constraints takes the drift
with $\mathbf u'$ on the side, for that virial alone, and leaves the
state of the plain step to the bit. The argument fails where the
velocities change within the drift: under Langevin dynamics, whose
friction takes $\mathbf u$ to $c\,\mathbf u + \dots$ at its middle
(Section 6.3), the drifts differ by $h(1 + c)\mathbf v_\parallel$ and the
stored velocities by $-\tfrac{1-c}{2}\mathbf v_\parallel$, and in the step
that scales the cell (Section 6.4) by $\tfrac{1/\mu - 1}{2}
\mathbf v_\parallel$. There every leapfrog step drifts with $\mathbf u'$,
as velocity Verlet does; on a dipeptide in water at 2 fs and
$\gamma$ = 1/ps a step with $\mathbf u$ leaves the velocities
$1.3\times10^{-3}$ nm/ps away, and a NumPy reference of the step with
constraints agrees with MDIR's within $2\times10^{-12}$ nm/ps
(`test/Driver/leapfrog-langevin-reference.test`). In the deterministic
mode a leapfrog run ends in the same state to the bit whatever steps
write rows of energies (`test/Driver/leapfrog-energy-step.test`). A run
that starts leapfrog from velocities of time 0
takes $\mathbf v_{-\frac12} = \mathbf v_0 - h\mathbf a_0$.

After leapfrog barostat coupling, store
$\mathbf v_\mathrm{stored}=\mathcal P_{\mathbf x_n}
(\mathbf v_\mathrm{coupled}-h\mathbf a_n)$
(D393). Projecting this backward half-kick
removes its dependence on constraint-normal force components while
preserving the projected full-step velocity used by the couplings and
the constrained trajectory to rounding. H5MD and checkpoints retain the
half-step offset $-0.5$.

**Brownian dynamics** (`integrator = "BROWNIAN"`, D163b) is the limit of
Langevin dynamics in which the friction damps the momenta faster than the
forces change. Langevin's equation for particle $i$,
$m_i\,d\mathbf v_i = \mathbf F_i\,dt - m_i\gamma\,\mathbf v_i\,dt +
\sqrt{2m_i\gamma k_BT_0}\,d\mathbf W_i$, with the inertial term dropped
gives the overdamped equation

$$
d\mathbf x_i = \frac{\mathbf F_i}{m_i\gamma}\,dt + \sqrt{2D_i}\,d\mathbf W_i,
\qquad D_i = \frac{k_BT_0}{m_i\gamma},
$$

whose density obeys the Smoluchowski equation $\partial_t p =
\sum_i \nabla_i\cdot D_i(\nabla_i p - \beta\mathbf F_i\,p)$ with
$\beta = 1/k_BT_0$. Its flux vanishes for $p \propto e^{-\beta U}$, so the
positions are sampled canonically; the momenta are not variables of the
dynamics. The friction $\gamma$ (`friction` of `[dynamics]`, 1/ps) and the
mass set the mobility $1/(m_i\gamma)$: like Langevin dynamics with one
friction, light atoms move fastest. The step is that of Euler and
Maruyama, the step of [[Ermak1978]](references.md#ermak1978) without hydrodynamic interactions,
$\mathbf x' = \mathbf x_n + \Delta t\,\mathbf F_i(\mathbf x_n)/(m_i\gamma) +
\sqrt{2D_i\Delta t}\,\mathbf R_i$, with $\mathbf R_i$ three normal numbers
of the particle and the step from stream 2 (Section 6.6), written as a
velocity $\mathbf u$ that the drift takes over $\Delta t$; then the
constraints $\mathcal C$, the correction $(\mathbf x_{n+1} -
\mathbf x')/\Delta t$, and the placement of the virtual sites, as above,
and no kick. The velocities stored are $(\mathbf x_{n+1} - \mathbf
x_n)/\Delta t$, whose kinetic energy is about $2/(\gamma\Delta t)$ times
$\tfrac12N_fk_BT_0$; the log therefore has no kinetic energy, temperature,
total, or conserved energy, and the pressure takes the kinetic energy of
the momenta that the limit leaves Maxwellian at $T_0$, $\tfrac12N_fk_BT_0$.
The drift and the noise of a step grow as $1/(m_i\gamma)$, so with
constraints the hydrogens limit the step: a random displacement of the
lightest atom beyond 0.005 nm is warned of. The step is accurate to
first order in $\Delta t$: in a harmonic well $U = \tfrac k2\lvert\mathbf
x\rvert^2$ it is $\mathbf x' = (1 - a)\mathbf x + \sqrt{2D\Delta t}\,
\mathbf R$ with $a = k\Delta t/(m\gamma)$, whose stationary variance along
each axis, $\sigma^2 = 2D\Delta t/(1 - (1-a)^2) = (k_BT_0/k)/(1 - a/2)$,
exceeds the canonical $k_BT_0/k$ by a fraction $a/2$. On 125 atoms in
wells of their own at 150 K the mean energy of the wells is 62.38 ± 0.16
kcal/mol at $a = 0.21$ against 62.43 for the step and 55.89 canonically,
and 56.38 ± 0.15 at $a = 0.021$ against 56.48; the energies 10 steps
apart are correlated by 0.657 ± 0.012 at $a = 0.021$, against
$(1-a)^{20} = 0.655$ (`brownian.test`).

**Precision.** In the mixed mode the positions, the velocities, and the
loops over particles (the kicks, the drift, the correction) are f64; the
kernels of the constraints compute in f32 on displacements taken in f64
(Section 7.1). The kick, the drift, the constraints, and the correction
are one kernel on a device (Section 8.2).

## 6.2 Constraints

The constraints are of two kinds: the bonds of hydrogen atoms in groups
of SHAKE, a heavy atom 0 with one to three hydrogen atoms $k$, at lengths
$d_k$; and rigid waters of three sites. Both sets are disjoint, and their
union is an `md.disjoint_union` (Section 3.2).

**Bonds by Newton's method** (M-SHAKE, [[Krautler2001]](references.md#krautler2001)). For a bond
$l = (a, b)$ the correction moves $b$ by $+\lambda_l\mathbf s_l/m_b$ and $a$
by $-\lambda_l\mathbf s_l/m_a$ along the old bond
$\mathbf s_l = \mathbf x^n_b - \mathbf x^n_a$, which conserves the
momentum of the group [[Ryckaert1977]](references.md#ryckaert1977). The new bond is

$$
\mathbf r_k(\boldsymbol\lambda) = \mathbf r'_k + \sum_l w_{kl}\,\lambda_l\,\mathbf s_l,
$$

with $\mathbf r'_k$ the bond of the unconstrained positions and $w_{kl}$
what bond $l$ moves bond $k$ by per unit of $\lambda_l\mathbf s_l$: the
inverse mass of each member that the two bonds share, with its sign. For
a group of SHAKE, whose bonds all start at atom 0,
$w_{kl} = \delta_{kl}/m_k + 1/m_0$. The constraints
$g_k(\boldsymbol\lambda) = \lVert\mathbf r_k\rVert^2 - d_k^2 = 0$ are
solved by Newton's method, each iteration solving the linearization at
the current bonds exactly:

$$
\sum_l 2\,(\mathbf r_k\cdot\mathbf s_l)\,w_{kl}\;\delta\lambda_l = d_k^2 - \lVert\mathbf r_k\rVert^2 ,
$$

by Gaussian elimination of at most 3 × 3. The error squares with each
iteration whatever the ratio of the masses; MDIR takes a fixed six
iterations, with no test of convergence, so that the kernel has no
divergent loop. The iteration of SHAKE by sweeps over the bonds converges
at a rate set by $m_\text{H}/m_\text{X}$, which repartitioned masses of
hydrogen make about $1/2$; with 12 sweeps steps of 4 fs were unstable
(Section 12). The old bond is taken in the periodic image of the new
one: with $\mathbf r^\text{mi}_l$ the new bond in the minimum image and
$\mathbf n$ the stored positions,
$\mathbf s_l = (\mathbf x^n_b - \mathbf x^n_a) + [\mathbf r^\text{mi}_l -
(\mathbf n_b - \mathbf n_a)]$, so a group that straddles the boundary of
the cell is solved in one image. The kernel carries the displacement of
each member, starting from zero, rather than its position; Section 7.3
explains why that matters in f32.

For an isolated one-bond group, `analytic_bonds = true` enables a
quadratic specialization (D128). With $\mathbf r$ the predicted bond,
$\mathbf s$ the old bond, $e=d^2-\mathbf r\cdot\mathbf r$, and
$b=\mathbf r\cdot\mathbf s$, the near root is evaluated as

$$
t = \frac{e}{b+\sqrt{b^2+(\mathbf s\cdot\mathbf s)e}},\qquad
\lambda = \frac{t}{1/m_a+1/m_b}.
$$

The changes are $-\lambda\mathbf s/m_a$ and
$+\lambda\mathbf s/m_b$, passed through the same impulse and virial
machinery. Rationalizing the root avoids cancellation for small
corrections. The candidate is accepted only when $b>0$ and its original
squared-distance residual is at most $10^{-12}d^2$ in double precision,
or $10^{-6}d^2$ in mixed or single precision. Ordered comparisons reject
NaNs; other candidates use the existing six-step Newton solver. This
fallback retains the default solver's fixed-iteration limitations and
does not add a general convergence guarantee. The option defaults to
false. On a synthetic gas of 1,728 noninteracting diatomics, the CPU
complete-stage median changed from 0.413 to 0.252 ms/step (1.64 times);
the small GPU case and the 23,558-atom JAC protein/water case showed no
resolved improvement. These measurements do not establish a speedup for solvated proteins; the benchmark inputs and
results, tagged with the base commit of each comparison, are in
`scripts/benchmarks/constraints/`. The old-bond image construction also
applies to triclinic cells; the tilted-face regression in Section 9.5
compares the analytic and Newton projections on CPU and GPU.

**Rigid water.** In double precision, a water is solved by SETTLE
[[Miyamoto1992]](references.md#miyamoto1992), in closed form: with $r_c = d_\text{HH}/2$, the height
$h = (d_\text{OH}^2 - r_c^2)^{1/2}$, and the distances of O and of the
hydrogens from the center of mass along it, $r_a = 2m_\text{H}h/(m_\text{O} +
2m_\text{H})$ and $r_b = h - r_a$, the new positions follow from three
rotations of the canonical triangle in a frame built from the old
molecule and the new center of mass. Below double precision the same
waters are solved by the Newton iteration above on their three
distances, O–H₁, O–H₂, and H₁–H₂, with the full signed $3\times3$
$w_{kl}$ (D112). Section 7.3 derives why: SETTLE computes absolute
positions, whose rounding in f32 becomes, through
$(\mathbf x_{n+1} - \mathbf x')/\Delta t$, a random error of the
velocities that heats the system; M-SHAKE carries the change itself, whose
rounding is relative to the change [[Jung2026]](references.md#jung2026).

**Velocities.** After the second kick, the velocities of each group are
projected so that every constrained distance has zero rate of change. For
a group of SHAKE with unit bond vectors $\mathbf e_j$ at $\mathbf
x_{n+1}$, the impulses $\tau_j$ along the bonds solve

$$
\sum_j A_{ij}\tau_j = -\mathbf e_i\cdot(\mathbf v_i - \mathbf v_0),
\qquad
A_{ij} = \frac{\delta_{ij}}{m_j} + \frac{\mathbf e_i\cdot\mathbf e_j}{m_0},
$$

and $\Delta\mathbf v_j = \tau_j\mathbf e_j/m_j$,
$\Delta\mathbf v_0 = -\sum_j\tau_j\mathbf e_j/m_0$. For a water the three
bonds O→H₁, O→H₂, H₁→H₂ give the same system with diagonal
$1/m_\text{O} + 1/m_\text{H}$, $1/m_\text{O} + 1/m_\text{H}$, $2/m_\text{H}$
and off-diagonal $\mathbf e_0\cdot\mathbf e_1/m_\text{O}$,
$-\mathbf e_0\cdot\mathbf e_2/m_\text{H}$, $\mathbf e_1\cdot\mathbf
e_2/m_\text{H}$, solved by Cramer's rule, in every precision.

**The virial of the constraints.** In velocity Verlet the positions
advance by $\tfrac{\Delta t^2}{2m}(\mathbf F + \mathbf G^\text{pos})$, so
the move $\boldsymbol\Delta_j$ that the solver made is the effect of a
force $\mathbf G^\text{pos}_j = 2m_j\boldsymbol\Delta_j/\Delta t^2$ over
the first half of the step; likewise the projection is the effect of
$\mathbf G^\text{vel}_j = 2m_j\Delta\mathbf v_j/\Delta t$ over the second
half. The virial of the step is the mean of the two halves, each at the
configuration where its force acts:

$$
\mathsf W_c = \tfrac12\Big[\sum_{j\ne 0}(\mathbf x^n_j - \mathbf x^n_0)\otimes\frac{2m_j\boldsymbol\Delta_j}{\Delta t^2}
+ \sum_{j\ne 0}(\mathbf x^{n+1}_j - \mathbf x^{n+1}_0)\otimes\frac{2m_j\Delta\mathbf v_j}{\Delta t}\Big].
$$

The forces of a group add to zero ($\sum_j m_j\boldsymbol\Delta_j = 0$),
so the displacements may be taken from member 0, whose term vanishes. At
the start, where no step has given the forces of the constraints, the log
takes $\sum_k(\mathbf x_k - \mathbf x_0)\cdot\mathbf G^0_k - 2K_\text{int}$
with $\mathbf G^0 = m\,\mathcal P(\mathbf F/m) - \mathbf F$, which keeps
the accelerations on the constraints, and $K_\text{int}$ the kinetic
energy of the motion within the group.

**Degrees of freedom.** $N_f = 3N_{m>0} - N_c - 3$, with
$N_c = 3N_\text{water} + \sum_\text{groups} n_\text{H}$; the three of the
center of mass are always subtracted.

**A failure of the constraints** (D278). The
constrained dynamics samples the surface $\chi_k(\mathbf x) = 0$ and the
velocities tangent to it: the count $N_f$ above, the virial
$\mathsf W_c$, and the temperature and the pressure of the log all assume
that every constraint holds after every step. Neither solver can always
make it hold. The projection of M-SHAKE along the old bond has a solution
only if the bond moved by less than its length (Section 6.7), its six
iterations converge only near that solution, and SETTLE in double
precision takes square roots that become those of negative numbers. A
step that leaves a group off the surface is not a step of the constrained
system: the group's bonds, which have no energy of their own, carry the
error into the following steps, and the kinetic energy of its motion
along the bonds counts toward a temperature whose $N_f$ leaves it out.
Each set (SETTLE, then each set of SHAKE) therefore tests, in the kernel
of its constraints, the bonds that the kernel gives, by the test of
Section 6.7: a group fails if
$\big\lvert\lVert\mathbf r_k\rVert^2/d_k^2 - 1\big\rvert$ is above
$10^{-8}$ in double precision and $10^{-4}$ below it for one of its bonds,
or is not a number. A failure stops the run with the step and the set,
as positions that are not numbers do (Section 4). The kernel of the
constraints yields, beside the change of each member, an `i1` that tells
whether its test is true for some tuple; on a device that kernel is the
integration kernel of the step (Section 8), whose thread at place 0 of a
failing group sets a flag of the set in memory of the host, and the host
reads the flags after the evaluation of the step, by which time it has
waited for a later flag of the neighbor structure, so that the test adds
neither a kernel nor a wait. A test by a loop of its own over the tuples of
each set, after the step, gives the same results and stops, and is kept
for comparison (`MDIR_CONSTRAINT_TEST=separate`). A failed set leaves its
positions off the surface, or, where SETTLE has no solution, not numbers,
which the build of the neighbor structure in that evaluation finds. In a
step with constraints that build therefore records its stop and the step
runs to its end, which the guards of Section 4 make safe: the failed set
is what the run reports, and the recorded stop ends the run after the
tests only if every set passed.

## 6.3 The thermostat

Velocity rescaling with a stochastic term [[Bussi2007]](references.md#bussi2007) acts at the end
of each period of $N_T$ steps (10 by default). First the motion of the
center of mass is removed, $\mathbf v_i \leftarrow \mathbf v_i - \mathbf
V_\text{cm}$, and its kinetic energy $K_\text{cm}$ goes to the bath; then
the kinetic energy $K_t$ of the remaining motion is rescaled. With
$\bar K = \tfrac12 N_f k_BT_0$, $c = e^{-N_T\Delta t/\tau_T}$, a normal
number $R_1$, and $S$ distributed as $\chi^2_{N_f-1}$,

$$
K' = K_t + (1 - c)\Big(\frac{\bar K(R_1^2 + S)}{N_f} - K_t\Big)
+ 2R_1\sqrt{\frac{c(1-c)\,K_t\bar K}{N_f}},
\qquad
\alpha = \sqrt{K'/K_t},
$$

which is the exact solution over the period of the stochastic
differential equation of [[Bussi2007]](references.md#bussi2007) for $K$. $K_t$
here is not the kinetic energy of the velocities of the step but that of
the optimal temperature of Section 6.5, $K_T = K + \tfrac23(K_\text{half} -
K)$ without the center of mass (D263); the factor $\alpha$
scales every velocity, which keeps the constraints of the velocities.
The reason is the configurational distribution. For one harmonic mode of
frequency $\omega$ the positions of velocity Verlet obey $x_{n+1} - 2x_n +
x_{n-1} = -\omega^2\Delta t^2x_n$, and in a stationary state
$\langle x_nx_{n+1}\rangle = (1 - \omega^2\Delta t^2/2)\langle x^2\rangle$.
The chord velocity $(x_{n+1} - x_n)/\Delta t$ of a half step then has
$m\langle v_{n+\frac12}^2\rangle = m\omega^2\langle x^2\rangle$ exactly, at
any stable step, while the velocity of the step, $(x_{n+1} -
x_{n-1})/2\Delta t$, has $m\langle v_n^2\rangle = m\omega^2\langle
x^2\rangle(1 - \omega^2\Delta t^2/4)$. The positions are canonical at the
temperature $T_c$ with $k_BT_c = m\omega^2\langle x^2\rangle$; $K_\text{half}$
measures $T_c$, $K$ reads it low by $\omega^2\Delta t^2/4$, and $K_T$ by
$\omega^2\Delta t^2/12$. A thermostat that holds $K$ at $\tfrac12N_fk_BT_0$
therefore holds the configurations of the fast modes above $T_0$. With
rigid water, whose rotations are the fast modes, the potential energy at a
fixed volume put the state 1.7 to 1.8 K above the target at 2 fs when the
thermostat held $K$, and 0.3 to 0.5 K above it when it held $K_T$ (7.3
and 2.0 K at 4 fs; #268), the distribution of the controlled $K_T$ being
canonical by a test of Kolmogorov and Smirnov. $K_T$ is not a homogeneous
quadratic function of the momenta, so the scaling by $\alpha$ gives it
$\alpha^2K_T$ only to the order of $K_\text{half} - K$, about 0.6% at 2 fs;
the variance of the controlled $K_T$ was within its error of the
canonical one at 2 fs and 2% below it at 4 fs. With constraints the step
that closes each period measures $K_\text{half}$ as the rows of the log do
(Section 6.5). $S$ is drawn as
$2\,\Gamma(\tfrac{N_f-1}{2}, 1)$ by the method of [[Marsaglia2000]](references.md#marsaglia2000), so
$N_f$ need not be an integer. One loop over particles applies
$\mathbf v \leftarrow \alpha(\mathbf v - \mathbf V_\text{cm})$, and the
bath takes $K_\text{cm} + (1 - \alpha^2)K$, the change of the kinetic
energy of the velocities scaled, which keeps the conserved
energy, the total plus the bath, flat when the dynamics conserve the
total. The velocity rescaled is that of time $n+1$ for velocity Verlet and
for leapfrog with a barostat, and the stored $\mathbf v_{n+\frac12}$ for
leapfrog alone. Without a thermostat the center of mass is removed only
if `center_of_mass_interval` asks.

**Langevin dynamics** (`method = "LANGEVIN"`, D135) acts in every step
instead, between the two halves of the drift: without constraints the
middle scheme of [[Zhang2019]](references.md#zhang2019), BAOAB in the
terms of [[Leimkuhler2013]](references.md#leimkuhler2013),

$$
\mathbf v \leftarrow \mathbf v + \tfrac{\Delta t}{2}\frac{\mathbf F}{m},\quad
\mathbf x \leftarrow \mathbf x + \tfrac{\Delta t}{2}\mathbf v,\quad
\mathbf v \leftarrow c\,\mathbf v + \sqrt{(1-c^2)\frac{k_BT}{m}}\,\mathbf R,\quad
\mathbf x \leftarrow \mathbf x + \tfrac{\Delta t}{2}\mathbf v,
$$

with $c = e^{-\gamma\Delta t}$ for the friction $\gamma$ and three normal
numbers $\mathbf R$ of the particle, then the evaluation and the second
half kick of Section 6.1. For a harmonic mode BAOAB samples the positions
exactly at any stable step [[Leimkuhler2013]](references.md#leimkuhler2013):
the friction and the noise act on the momenta of the middle, which a
symmetric drift around them leaves canonical. With constraints the
momenta live on the cotangent space of the constraint surface, and the
step is g-BAOAB, that of the Appendix of
[[Leimkuhler2016]](references.md#leimkuhler2016) with one drift in each A
(D265): B is the half kick followed by the projection
$\mathcal P_{\mathbf x}$ of the velocities on the constraints at $\mathbf x$
(RATTLE, SETTLE); A a drift of $\Delta t/2$, the constraints of the
positions along those before the drift (SHAKE, SETTLE), the velocities of
the displacement, and their projection at the new positions; O the
friction and the noise followed by $\mathcal P$; then A, the evaluation, and B.
Each part then preserves the constraint surface and its cotangent space,
as the splitting of [[Leimkuhler2016]](references.md#leimkuhler2016)
requires, and O draws the noise on that space. The middle scheme it
replaces, with one constraint of the positions after the whole drift,
let the friction and the noise act on velocities with a part along the
constraints: on 451 rigid TIP3P waters its state, from $\langle U\rangle$
at a fixed volume, was 1.4 K above the target at 2 fs and 4.8 K at 4 fs,
against −0.2 and −0.4 K for g-BAOAB (#268). The step that scales the cell
(Section 6.4) scales after O, between the two A. The momentum of the
center of mass is not kept, so
$N_f = 3N - N_c$ unless its motion is removed, and the log has no conserved
energy: the run does not count the energy that the friction and the noise
exchange with the bath. The pressure does not take the forces of the
constraints at all (Section 6.4). An ideal gas of 256 particles warmed from 10 K by a
bath of 300 K with $\gamma$ = 5/ps relaxes its kinetic energy at 9.6 ± 0.3/ps,
against $2\gamma$ = 10/ps.

**Nosé–Hoover chains** (`method = "NOSE-HOOVER"`, D163a) are the
deterministic thermostat. A chain of $M$ thermostats (`chain_length`, 3 by
default) with positions $\eta_j$, momenta $p_{\eta_j}$, and masses $Q_j$
extends the system [[Martyna1992]](references.md#martyna1992):

$$
\dot{\mathbf x}_i = \frac{\mathbf p_i}{m_i},\quad
\dot{\mathbf p}_i = \mathbf F_i - \frac{p_{\eta_1}}{Q_1}\mathbf p_i,\quad
\dot\eta_j = \frac{p_{\eta_j}}{Q_j},\quad
\dot p_{\eta_j} = G_j - \frac{p_{\eta_{j+1}}}{Q_{j+1}}\,p_{\eta_j},
$$

with $G_1 = 2K - N_fk_BT_0$, $G_j = p_{\eta_{j-1}}^2/Q_{j-1} - k_BT_0$
for $j > 1$, and no last term for $j = M$. These are not Hamiltonian, but
they conserve

$$
H' = U + K + \sum_{j=1}^M \frac{p_{\eta_j}^2}{2Q_j} + N_fk_BT_0\,\eta_1
+ k_BT_0\sum_{j=2}^M \eta_j ,
$$

and the compressibility of their flow, $\kappa = \nabla\cdot\dot{\mathbf
\Gamma} = -N_f\dot\eta_1 - \sum_{j\ge2}\dot\eta_j$ (the $N_f$ momenta that
the first thermostat damps, each later one damping the one before), is the
time derivative of $-(H' - U - K - \sum_j p_{\eta_j}^2/2Q_j)/k_BT_0$. The
invariant measure of a flow with compressibility $\kappa = -\dot w$ is
$e^{w}\,d\boldsymbol\Gamma$ [[Tuckerman1999]](references.md#tuckerman1999), so the stationary density
on the surface $H' = E$ is $\delta(H' - E)\,e^{N_f\eta_1 + \sum_{j\ge2}
\eta_j}$. Integrating out $\eta_1$ with the delta function leaves
$e^{(E - U - K - \sum_j p_{\eta_j}^2/2Q_j)/k_BT_0}$: the particles are
distributed as $e^{-(U + K)/k_BT_0}$, canonically, and each $p_{\eta_j}$ as
a Gaussian of variance $Q_jk_BT_0$, provided the dynamics are ergodic,
which the chain secures where a single thermostat ($M = 1$, the
Nosé–Hoover equations [[Nose1984]](references.md#nose1984), [[Hoover1985]](references.md#hoover1985)) does not, as on a
harmonic oscillator. With $N_f$ the degrees of freedom of Section 6.2 the
momentum of the center of mass, which the coupling removes, is left out of
$K$, as it is from the stochastic thermostats.

The masses take the form of [[Martyna1992]](references.md#martyna1992),
$Q_1 = N_fk_BT_0/\omega^2$ and $Q_j = k_BT_0/\omega^2$, with
$\omega = 2\pi/\tau_T$ for the period $\tau_T$ (`time_constant`).
Linearized about $\bar K$, with the work of the forces left out,
$\dot K \approx -2\bar K p_{\eta_1}/Q_1$ and $\dot p_{\eta_1} = 2\,\delta K$
give $\ddot{\delta K} = -(2N_fk_BT_0/Q_1)\,\delta K$: the kinetic energy
exchanges with the first thermostat with the period $\tau_T/\sqrt2$.

The chain acts where velocity rescaling does, at the end of each period of
$N_T$ steps: the Liouville operator of the chain, $iL_\text{NHC}$, which
holds every term above with $p_{\eta}$ or $G$ and the friction on
$\mathbf p$, is split from that of the particles symmetrically,
$e^{iL\,N_T\Delta t} \approx e^{iL_\text{NHC}h/2}\,(e^{iL_\text{VV}\Delta
t})^{N_T}\,e^{iL_\text{NHC}h/2}$ with $h = N_T\Delta t$, and the halves of
consecutive periods join into one action over $h$. That action is itself
factorized [[Martyna1996]](references.md#martyna1996) into $n_c$ equal parts, each
a sequence of seven over $w_kh/n_c$ with the Suzuki–Yoshida weights of
order six ($w_1 = w_7 = 0.78451361047756$, $w_2 = w_6 = 0.235573213359357$,
$w_3 = w_5 = -1.17767998417887$, $w_4 = 1 - 2(w_1 + w_2 + w_3)$), and each
of those, of length $s$, the symmetric sequence: $p_{\eta_M}$ by
$\tfrac s2 G_M$; for $j = M-1, \dots, 1$, $p_{\eta_j} \leftarrow
p_{\eta_j}e^{-s\dot\eta_{j+1}/2} + \tfrac s2G_j e^{-s\dot\eta_{j+1}/4}$;
the velocities of the particles by $e^{-s\,p_{\eta_1}/Q_1}$, and so
$K$ by its square; $\eta_j \leftarrow \eta_j + s\,p_{\eta_j}/Q_j$; then the
momenta again from $j = 1$ to $M$. The parts are $n_c = \lceil
50h/\tau_T\rceil$: one part of $h$ = 40 fs at $\tau_T$ = 0.5 ps took the
later thermostats of a liquid far from $T_0$ beyond what the factorization
follows, and the run failed. The factorization is accurate while each
part moves the chain little, $\lvert s\,\dot\eta_j\rvert \ll 1$. At
$n_c$ that holds for $\dot\eta_j$ of the order of their thermal size
$\sqrt{k_BT_0/Q_j} = \omega$ ($j \ge 2$), where $\lvert s\dot\eta_j\rvert
\le 1.32 \cdot 2\pi/50 \approx 0.2$. A chain driven far from equilibrium
leaves that range. For a negative weight $s < 0$, so the factor
$e^{-s\dot\eta_{j+1}/2}$ grows $p_{\eta_j}$ by $e^{\lvert
s\rvert\dot\eta_{j+1}/2}$ instead of damping it. The factorization undoes
the growth only to its order, and at $\lvert s\dot\eta_j\rvert$ of a few
the chain runs to infinity within one action. Identical harmonic wells
did that. Their atoms, starting at the centers, move as one oscillator, so
the kinetic energy the chain sees once a period, 5 radians of their
oscillation apart, swings by its whole size rather than by $1/\sqrt{N_f}$
of it. That drove $\dot\eta_3$ to $35\,\omega$, and the chain diverged at
$\lvert s\dot\eta_3\rvert \approx 6$, while a finely split chain stays
bounded there. The parts stay fixed before the run, as the time
reversibility of the factorization requires. After each action, a value
that is not finite, or a part that met $\lvert s\dot\eta_j\rvert > 3$,
stops the run before the velocities are scaled (D206). Up to 3 the
wells' potential energy is within 0.015 kJ/mol of a chain in 1000 parts;
beyond, the difference grows to kJ/mol. This is a guard on the scheme, not
a change of it: a run that it does not stop moves as before.
Beyond the stability of the parts, a chain
acting once a period follows a period $\tau_T$ shorter than about 20
periods of coupling poorly, which the run warns of. The chain is a few numbers, moved on the host,
which returns $\alpha$ for the loop over particles. The chain is driven by
$K_T$ in place of $K$ in $G_1$, as velocity rescaling is
(D263), while its friction scales $K$; $H'$ is then no
longer a constant of the motion (the investigation of #268 measured it
drifting by $9\times10^{-3}$ of its value over 5 ns at 2 fs). The bath
therefore takes what the scaling takes from the particles,
$(1 - \alpha^2)K$, exactly, as under velocity rescaling, and the log's
conserved energy is the effective energy of
[[Bussi2007]](references.md#bussi2007), which measures the error of the
integration of the particles alone.
The checkpoints keep the chain. On the mixture of 256 particles of
`thermostat.test` at 150 K ($N_f = 765$, $\tau_T$ = 1 ps, $N_T = 10$,
$\Delta t$ = 4 fs, 400 ps after 80 of equilibration), the mean kinetic
energy is $0.9997\,\bar K$ and its standard deviation $1.017$ times the
canonical $\sqrt{N_f/2}\,k_BT_0$, and the samples are those of
$\Gamma(N_f/2, k_BT_0)$ by a test of Kolmogorov and Smirnov ($p = 0.11$);
$H'$ drifts by $1.9\times10^{-4}\,k_BT_0$ per particle per ns.

## 6.4 The barostat

Stochastic cell rescaling [[Bernetti2020]](references.md#bernetti2020) couples the cell to a
pressure $P_0$ every $N_P$ steps, $N_P = N_T$ by default, and a barostat
requires the thermostat. The intervals may differ (below, *Intervals of the couplings*). The scaling moves each group $g$ that the constraints keep
rigid by its center $\mathbf X_g$, and every other particle alone, so the
pressure conjugate to it is that of the groups
(D264, [[Jung2020]](references.md#jung2020)). The
virial theorem for the centers, $\tfrac{d}{dt}\langle\sum_g\mathbf
X_g\cdot\mathbf P_g\rangle = 0$, gives $3PV = \langle2K_g +
\mathrm{tr}\,\mathsf W_g\rangle$, and the forces of the constraints, which
sum to zero within a group, are not in $\mathbf F_g$. Under velocity
Verlet with constraints a center moves by its force alone,
$\mathbf P_g(t\pm\tfrac{\Delta t}{2}) = \mathbf P_g(t) \pm
\tfrac{\Delta t}{2}\mathbf F_g(t)$, so the mean of the kinetic energies of
the centers at the half steps is $K_{\text{half},g} = K_g +
\tfrac{\Delta t^2}{8}\sum_g\lVert\mathbf F_g\rVert^2/M_g$ exactly
[[Jung2020]](references.md#jung2020), eq. 42, under Langevin dynamics as
well, whose noise acts away from the half kicks. The kinetic energy that
satisfies the discrete virial theorem is that of the half steps (the
argument above, applied to the centers; [[Jung2018]](references.md#jung2018)).
The internal pressure for the strain is

$$
P = c\,\frac{2K_{\text{half},g} + \mathrm{tr}\,\mathsf W_g + C/V}{3V},
$$

with $c = 16.6053906717$ bar nm³ mol/kJ, $K_{\text{half},g}$ without the
center of mass, before the thermostat, and $C/V$ the virials of the
dispersion correction and of the neutralizing background at the current
volume (Section 5). Neither a measured half step nor a virial of the
constraints enters: with the kinetic energy of the atoms, the rotational
kinetic energy of the rigid waters and the centripetal part of their
constraint virial cancel only if both are taken from the same velocities,
which the step of Langevin dynamics does not offer. In continuous time the
cancellation is an identity. With $m_i\ddot{\mathbf x}_i$ the force on atom $i$
and its constraint forces, $\mathbf x_i = \mathbf X_g + (\mathbf x_i -
\mathbf X_g)$ splits the virial of the atoms into $\mathsf W_g$ and an
internal part; in a rigid group $\tfrac{d^2}{dt^2}\lVert\mathbf x_i -
\mathbf X_g\rVert^2 = 0$, and $\sum_{i\in g}m_i(\mathbf x_i - \mathbf X_g)
= 0$ removes $\ddot{\mathbf X}_g$, so

$$
\sum_g\sum_{i\in g}\mathbf x_i\cdot m_i\ddot{\mathbf x}_i
= \mathrm{tr}\,\mathsf W_g + \sum_g\sum_{i\in g}m_i(\mathbf x_i - \mathbf X_g)\cdot\ddot{\mathbf x}_i
= \mathrm{tr}\,\mathsf W_g - \sum_g\sum_{i\in g}m_i\lVert\mathbf v_i - \dot{\mathbf X}_g\rVert^2
= \mathrm{tr}\,\mathsf W_g - 2(K - K_g),
$$

and $2K$ plus the trace of the virial of the atoms is $2K_g +
\mathrm{tr}\,\mathsf W_g$, provided $K$ and the constraint forces belong
to the same velocities. Without constraints
the pressure is the $P_\text{half}$ of the log of D203, unchanged. With $\lambda = \sqrt V$, which makes the noise
additive, and $f = \beta_T N_P\Delta t/\tau_P$ (compressibility $\beta_T$,
time constant $\tau_P$), one step of Euler and Maruyama of eq. (S7) of
[[Bernetti2020]](references.md#bernetti2020) is

$$
\lambda' = \lambda - \frac{f\lambda}{2}\Big(P_0 - P - \frac{k_BT\,c}{2V}\Big)
+ \sqrt{\frac{k_BT\,c\,f}{2}}\,R,
\qquad
\Delta\varepsilon = 2\ln\frac{\lambda'}{\lambda},\qquad \mu = e^{\Delta\varepsilon/3}.
$$

The edges of the cell are multiplied by $\mu$; a run stops if an edge
falls below $2r_c$, where the minimum image would miss pairs.

**Semi-isotropic coupling** (D119). A bilayer normal to $z$ needs its
area and its height coupled apart: x and y scale together by the strain
of the area $\varepsilon_{xy} = \ln A$, from the mean of their pressures,
and z by that of the height $\varepsilon_z = \ln L_z$, from its own, by
eqs. (9a) and (9b) of [[Bernetti2020]](references.md#bernetti2020). The pressure of axis $a$ is

$$
P_{aa} = c\,\frac{2K_a + W_{aa} + C/(3V)}{V},
$$

with $K_a$ the kinetic energy along $a$ without the center of mass, and
one step of Euler and Maruyama over the period is

$$
\Delta\varepsilon_{xy} = -\frac{2f}{3}\Big(P_0 - \frac{\gamma}{L_z} - \frac{P_{xx} + P_{yy}}{2}\Big) + \sqrt{\frac{4k_BT\,c\,f}{3V}}\,R_0,
\qquad
\Delta\varepsilon_z = -\frac{f_z}{3}\big(P_0 - P_{zz}\big) + \sqrt{\frac{2k_BT\,c\,f_z}{3V}}\,R_1,
$$

$\mu = (e^{\Delta\varepsilon_{xy}/2}, e^{\Delta\varepsilon_{xy}/2}, e^{\Delta\varepsilon_z})$,
with $f_z$ from the compressibility of z, $\gamma$ the surface tension
times the number of surfaces (1 dyn/cm = 10 bar nm), and $R_0$, $R_1$ the
first two normal numbers of the step. The stationary density of the pair
follows from the equation of Fokker and Planck: with
$D_{xy} = 2k_BT\beta/(3V\tau_P)$ and the drift $A_{xy}$ of the first,
zero flux, $A_{xy}\rho = \partial_{\varepsilon_{xy}}(D_{xy}\rho)$, holds for

$$
\rho(\varepsilon_{xy}, \varepsilon_z) \propto A L_z\,e^{-(P_0V - \gamma A + F)/k_BT},
$$

since $\partial_{\varepsilon_{xy}}(P_0V - \gamma A + F) = V(P_0 - \gamma/L_z -
P_\parallel)$ with $P_\parallel = -L_z^{-1}\partial F/\partial A$, the mean of
$(P_{xx} + P_{yy})/2$ over the particles, and in the same way for the
height; $A L_z$ is the Jacobian of $(\ln A, \ln L_z)$. That is the
ensemble at constant normal pressure and surface tension. Without
tension the sum of the two steps is the step in $\ln V$ of eq. (5), whose
noise depends on the volume; the step in $\lambda$ above does not, and
the two agree to first order in the period. With the compressibility of z
zero, the height is kept to the bit. Positions scale by $\mu_a$ along
axis $a$ (rigid groups with their centers), velocities by $1/\mu_a$, and
a triclinic cell by $H\,\mathrm{diag}(\boldsymbol\mu)$, each tilt with
its column, so that the particles keep their lattice coordinates and the
cell stays lower triangular and reduced (D127); and
the work of a scaling below is a sum over the axes, with $K_a$ and the
diagonal of the virial of the groups in place of $K$ and the trace; the
pressure of axis $a$ takes $K_{\text{half},g,a}$ and $W_{g,aa}$.

The log and the file of energies report the cell area beside its volume
for every barostat coupling (D170), labeled `AREA_XY` in the
log and `area_xy` in the column file. This is the geometric area
$A = \lVert \mathbf a \times \mathbf b \rVert$ of the face spanned by
the first two cell vectors, in Å². In the reduced triangular frame,
$\mathbf a = (L_x, 0, 0)$ and $\mathbf b = (b_x, L_y, 0)$, so
$A = L_x L_y$ even when $b_x$ is nonzero. It is the area that the
semi-isotropic strain scales; an area per lipid additionally needs the
number of lipids in each leaflet, which the output does not infer. For
membrane analysis, this face is the membrane area only when its normal
is along z.

**Anisotropic coupling** (`coupling = "ANISOTROPIC"`, D163c) scales each
axis by the strain of its own edge, $\varepsilon_a = \ln L_a$, from its own
pressure and noise, the step of z above on each axis:

$$
\Delta\varepsilon_a = -\frac{f_a}{3}\big(P_0 - P_{aa}\big) + \sqrt{\frac{2k_BT\,c\,f_a}{3V}}\,R_a,
\qquad \mu_a = e^{\Delta\varepsilon_a},
$$

with $f_a$ from the compressibility $\beta_a$ of the axis (`compressibility`
as three numbers; 0 keeps the edge to the bit) and $R_a$ the first three
normal numbers of the step. With $D_a = k_BTc\,f_a/(3V)$ and the density
$\rho \propto V e^{-(P_0V + F)/k_BT}$ in $(\varepsilon_x, \varepsilon_y,
\varepsilon_z)$, whose factor $V = L_xL_yL_z$ is the Jacobian of the
strains, $\partial_{\varepsilon_a}\ln\rho = 1 + V(P_{aa} - P_0)/k_BT$ with
$P_{aa} = -L_a\,\partial F/\partial L_a/V$ in the mean; the zero flux,
$A_a\rho = \partial_{\varepsilon_a}(D_a\rho)$, then requires $A_a =
D_a\partial_{\varepsilon_a}\ln\rho + \partial_{\varepsilon_a}D_a =
D_aV(P_{aa} - P_0)/k_BT$, since $D_a \propto 1/V$ falls along
$\varepsilon_a$ by exactly what the factor $V$ of $\rho$ adds: the drift
above. That is the ensemble at constant pressure in a cell whose three
edges are free, with no term in $k_BT/V$. The three steps sum to a step in
$\ln V$ with the drift and the noise of isotropic coupling. A liquid has no
stiffness against a change of shape at constant volume, so its edges
wander, $\ln(L_x/L_y)$ diffusing freely: anisotropic coupling is for solids,
membranes with a crystal, or a cell under different stresses, and a liquid
run long enough reaches an edge of $2r_c$, where the run stops. A flexible
cell, with shear, needs the off-diagonal virial and is another decision. An
argon crystal of 864 atoms at 40 K keeps its cubic shape, edges within
0.03 Å of the isotropic 32.100 Å and of those of OpenMM's anisotropic
Monte Carlo barostat, with the volume and its spread of isotropic coupling
(D163c).

**Scaling.** A free particle moves to $\mu\mathbf x$; a water or a group
of SHAKE moves with its center of mass, $\mathbf x_j \to \mu\mathbf X +
(\mathbf x_j - \mathbf X)$, with $\mathbf X$ taken in the minimum image,
since stretched bonds would be taken back by the next step's constraints
with a change of the velocities that heats the system. Velocities are
multiplied by $1/\mu$. The neighbor structures stay valid under the
scaling if the test of Section 4.1 holds, so a change of the cell does not
force a build (D80).

**The work of a scaling.** The conserved energy must take away the energy
a scaling gives the system. `work = "TROTTER"` (D92), which `AUTO` takes with constraints (below), scales
within the drift of the last step of a period, after eqs. (S12a–d) of
[[Bernetti2020]](references.md#bernetti2020): the step kicks half, drifts half, scales the positions
by $\mu$ and the velocities by $1/\mu$, drifts the other half,
constrains, and evaluates in the new cell. The scaling changes the kinetic
energy by $(\mu^{-2} - 1)K_{1/2}$, with $K_{1/2}$ that of the half-drifted
velocities, and the potential energy by
$\Delta U = -\int\mathcal W\,d\ln\mu$, which the trapezoid over the virials
before and after gives to second order:

$$
\Delta E_\text{sys} = (\mu^{-2} - 1)K_{1/2} - \ln\mu\cdot\tfrac12(\mathcal W_b + \mathcal W_a),
\qquad
\mathcal W = \sum_g\mathbf X_g\cdot\mathbf F_g + C/V .
$$

$\mathcal W$ is the virial of the groups that move as wholes, with
$\mathbf X_g$ the center of mass of group $g$ (a free particle is a group
of one) and $\mathbf F_g$ the total force on it; it is $-dU/d\ln\mu$
when the groups scale with their centers. In a periodic cell it is taken
from the virial of an evaluation and the places within each group,

$$
\sum_g\mathbf X_g\cdot\mathbf F_g
= \mathrm{tr}\,\mathsf W_\text{eval} - \sum_g\sum_{j\in g}(\mathbf x_j - \mathbf X_g)\cdot\mathbf F_j ,
$$

with the forces after the virtual sites have given theirs to their atoms
(a linear site leaves the virial as it is). The forces of the
constraints do not enter: they are internal to the groups and drop out
of both sums. The virial of the step, which has those of the
constraints, gives the same with twice the internal kinetic energy:
since $\sum_j m_j(\mathbf x_j - \mathbf X) = 0$,

$$
\frac{d}{dt}\sum_j m_j(\mathbf x_j - \mathbf X)\cdot(\mathbf v_j - \mathbf V)
= \sum_j m_j\lVert\mathbf v_j - \mathbf V\rVert^2 + \sum_j(\mathbf x_j - \mathbf X)\cdot\mathbf F_j ,
$$

and the left side is half the second derivative of the moment of inertia
about the center, zero for a rigid group, so $-\sum_j(\mathbf x_j -
\mathbf X)\cdot\mathbf F_j = 2K_\text{int}$ with $\mathbf F_j$ the forces
with those of the constraints, and $\mathcal W = \mathrm{tr}\,\mathsf
W + 2K_\text{int} + C/V$. MDIR counted so first, and the count was biased
with rigid groups: the identity needs the forces of the constraints of
one configuration, and in the step that scales, the constraints of the
positions take the forces of its start, before the scaling, and those of
the velocities the forces after it. The error of $\mathcal W_a$ is then
of first order in $\ln\mu$, and the trapezoid errs by a term of second
order of one sign: on 1039 rigid OPC waters the conserved energy drifted
by $-234$ kcal/mol/ns, at every period, and from the evaluations it
drifts by $+12.7 \pm 13$ (D116). The virial of the groups is also exact
for a group of SHAKE with two or three hydrogens, whose angles bend.
The virials before and after are those of the
evaluations around the scaling, half a step from it, so the trapezoid is
an approximation of the work, and the conserved energy carries its error
(below). Eqs. (S13a) and (S15) of that
paper, which write the step as one formula, leave out the scaling of the
positions and have $\Delta t$ for $\Delta t/2$; MDIR follows eqs.
(S12a–d) (D92). Three other counts are available:
`TROTTER_FIRST_ORDER` takes $\mathcal W_b$ alone and saves a virial;
`EXACT` scales at the end of the period, evaluates $U$ at the scaled
positions, and takes $U(\mathbf x') - U(\mathbf x) + C\,(1/V' - 1/V) +
(\mu^{-2} - 1)\alpha^2K_t$, starting the next step from the forces it
computed, where $C/V$ is the energy of the terms that are constants of
the volume, the correction for the dispersion and the background of a
net charge (Section 5), which `md.evaluate` leaves out. Before that term
was counted, the conserved energy carried $E_c(V) - E_c(V_0)$: on the
ff19SB peptide in OPC water compressed by the barostat, $-1.47$ kcal/mol
after 2 ps, exactly the dispersion correction of $-30.24$ kcal/mol times
$V_0/V - 1 = 0.0487$;
`FIRST_ORDER`, as GROMACS does, takes $-(\mu - 1)\mathcal W + (\mu^{-2} -
1)\alpha^2K_t$, from the trace of the virial of the step with twice the
internal kinetic energy, an identity of the trace that holds for each
axis only in the mean, and is for isotropic coupling only.

**What the counts give.** On a Lennard–Jones mixture over 80 ps and five
seeds at $\tau_P = 1$ ps, the conserved energy drifts per step by
$(0.7\pm0.6)\times10^{-6}\,k_BT$ under the Trotter count at $N_P = 2$,
$(3.6\pm2.4)\times10^{-6}$ at 10, and $(2.2\pm1.2)\times10^{-5}$ at 100;
counted exactly, within $3\times10^{-7}$ of zero; counted to first order,
about $4\times10^{-3}$ (D92). The first-order count leaves the second
order of the change of the potential energy, whose mean over the noise is
proportional to its variance and so to $f$: a drift that neither the step
nor the period reduces, only $\tau_P$ (tri-alanine in 1218 OPC waters:
2.13 kcal/mol/ps at $\tau_P$ = 2 ps, 0.52 at 8 ps, and 0.011 counted
exactly, D77).

The error of the Trotter count needs a strain, grows as $1/\tau_P$ and
at least as $\Delta t^2$, and hardly depends on $N_P$ on the system where
it was resolved (#1076). On a 34,779-atom protein–DNA system in a
hexagonal cell (semi-isotropic coupling, leapfrog, $\Delta t$ = 2 fs,
$\tau_P$ = 1 ps, $N_P = 50$, mixed precision on an RTX 4090, 200 ps each,
the $\pm$ the standard error of five block slopes), each scaling adds
about 0.19 kcal/mol ($0.31\,k_BT$), and the conserved energy drifts by
$+1.87\pm0.16$ kcal/mol/ps, against $-0.017\pm0.022$ counted exactly
and $+0.004\pm0.026$ at a compressibility of $10^{-12}$ /atm, where the
cell does not move. It is $+1.59\pm0.06$ at $N_P = 10$, $+0.41\pm0.09$
at $\tau_P$ = 4 ps, $+0.35\pm0.06$ at 1 fs, $+0.51\pm0.08$ under
velocity Verlet, and $+1.81\pm0.24$ in double precision. On a box of
1618 TIP3P waters (4,854 atoms, a hexagonal cell) with the same
settings over 100 ps, no drift was resolved: $+0.001\pm0.053$
kcal/mol/ps, and none in any variant tried (isotropic,
anisotropic, velocity Verlet, $N_P = 1$, 1 fs, double precision). Why
the error is so much larger on the first system, and larger under
leapfrog, is open. It is an error of the count, not of the sampling:
with constraints, over 2 ns each, $\langle V\rangle$ under the Trotter
count differs from that counted exactly by
$(1.3\pm1.4)\times10^{-4}$ of it, the standard deviation of $V$ is 0.99
of it, and the isothermal compressibility from that deviation, the
variance of $V$ over $k_BT\langle V\rangle$, is
$(6.99\pm0.24)\times10^{-5}$ against $(7.12\pm0.21)\times10^{-5}$ /bar.
With constraints `AUTO` keeps `TROTTER` for its rate (below). `EXACT` costs one evaluation
per period, 2.6% of the rate at $N_P = 50$ (697.1 against 715.8 ns/day
with `TROTTER`) and 7.0% at $N_P = 10$ (593.7 against 638.6) on that
system, one run each, and is the
count to take when the conserved energy is the diagnostic.

**The closing steps and the gain of a scaling** (D469, #1084). `work` chooses the closing steps of a period as well as the count. Under `TROTTER` and `TROTTER_FIRST_ORDER` the strain comes from the pressure at $\mathbf x_{n+1}$ and the scaling acts at $\mathbf x_{n+3/2}$, in the middle of the drift of the next step, half a step after the measurement. Under `EXACT` it acts on $\mathbf x_{n+1}$, where the pressure was measured, and the run evaluates again. Without constraints the two sample differently, and the cause is the response of the stiff bonds to the strain.

To first order in the deviation of the pressure, the steps above strain axis $a$ of channel $\xi$ by $\Delta\varepsilon_a = \tfrac{f_\xi}{3}(P_\xi - P_0)$. Here $P_\xi$ is the mean of $P_{aa}$ over the axes $\mathcal A_\xi$ that the channel scales together: the three axes under isotropic coupling, x and y or z under semi-isotropic coupling, each axis under anisotropic coupling. $f_\xi = \beta_\xi N_P\Delta t/\tau_P$ takes the compressibility of the channel. The drift of the barostat is chosen so that the stationary density is that at constant pressure, $\propto V^Ne^{-(P_0V + F)/k_BT}$. The volume therefore relaxes by about $N_P\Delta t/\tau_P$ of its deviation per period, since $\beta_T$ is the isothermal response, $-\partial\ln V/\partial P$ after the system has relaxed.

The pressure that the next measurement sees responds at once, at the configuration that the scaling made. A free particle moves as $x_{ia} \to x_{ia}e^{\Delta\varepsilon_a}$, so a bond that the constraints do not keep is stretched with the cell. Take $U_i = \tfrac12k_i(r_i - r_{0,i})^2$ with direction $\hat{\mathbf n}_i$. Its virial is $\mathsf W_{aa} = -k_i(r_i - r_{0,i})r_in_{ia}^2$, and $\partial r_i/\partial\varepsilon_b = r_in_{ib}^2$. Hence

$$
\frac{\partial\mathsf W_{aa}}{\partial\varepsilon_b}
= -k_i\big[r_i^2n_{ia}^2n_{ib}^2 + (r_i - r_{0,i})\,r_in_{ia}^2(2\delta_{ab} - n_{ib}^2)\big].
$$

In the canonical ensemble the stretch of a harmonic bond has variance $k_BT/k_i$ and mean $2k_BT/(k_ir_{0,i})$, from the Jacobian $r^2$. The mean of the bracket is therefore $k_ir_{0,i}^2n_{ia}^2n_{ib}^2$ to a relative $O(k_BT/(k_ir_{0,i}^2))$, which is $5\times10^{-4}$ for the O–H bond of TIP3P. Over random orientations $\langle n_a^2n_b^2\rangle = (1 + 2\delta_{ab})/15$. This is the affine, or Born, part of the elastic response of the bonds [[AllenTildesley2017]](references.md#allentildesley2017). A deviation $\delta P_\zeta$ of the bond part of the measured pressures is then followed, at the next measurement, by

$$
\delta P_\xi' = \delta P_\xi - \sum_\zeta\Gamma_{\xi\zeta}\,\delta P_\zeta,
\qquad
\Gamma_{\xi\zeta} = \frac{f_\zeta}{3\lvert\mathcal A_\xi\rvert}\sum_{a\in\mathcal A_\xi}\sum_{b\in\mathcal A_\zeta}\frac{c\sum_ik_ir_{0,i}^2\,(1 + 2\delta_{ab})}{15V},
$$

and $G_P$ is the largest eigenvalue of $\mathsf\Gamma$. Every entry of $\mathsf\Gamma$ is positive, so that eigenvalue is real (Perron–Frobenius). For isotropic coupling

$$
G_P = \frac{\beta_T\,c\sum_ik_ir_{0,i}^2\,N_P\Delta t}{9V\tau_P} = \beta_TB_\text{b}\,\frac{N_P\Delta t}{\tau_P},
$$

with $B_\text{b} = -\partial P/\partial\ln V$ the affine bulk modulus of those bonds. Semi-isotropic coupling has $\mathsf\Gamma = \tfrac{G_P}{5}\begin{pmatrix}4 & 1\\ 2 & 3\end{pmatrix}$, with eigenvalues $G_P$ (equal strains) and $0.4\,G_P$. Each channel alone has $0.8\,G_P$ (x and y) or $0.6\,G_P$ (z). Anisotropic coupling has $G_P$ and $0.4\,G_P$ twice.

Per period, the barostat moves the volume by the small fraction $N_P\Delta t/\tau_P$. It moves the bond part of the pressure by $G_P$, which is larger by $\beta_TB_\text{b}$: about 25 for flexible water. The map $\delta \to (1 - G_P)\delta$ overshoots for $G_P > 1$ and diverges for $G_P > 2$ when the scaling acts where the pressure was measured. A scaling half a step later lowers both thresholds. A linear model of one harmonic mode under leapfrog shows that direction but not the measured thresholds (#1084, item 10). The scaling drives the collective stretch of the bonds at the period of the coupling. The thermostat removes the energy it pumps in, and the run settles warmer and, from the extra kinetic pressure, at a larger volume. $G_P$ counts only the harmonic bonds and the terms of Urey and Bradley that are not constrained. An isotropic strain does not change an angle. The affine response of the intermolecular forces is left out.

The limits come from a box of 1618 flexible TIP3P waters (4,854 atoms, a hexagonal cell, PME with a 10 Å cutoff), with semi-isotropic coupling, v-rescale (0.5 ps), and leapfrog, in mixed precision on an RTX 4090. Each run lasts 1 ns and starts from a state equilibrated for 200 ps with `EXACT`; the first 100 ps are left out. Each row has three seeds per count. The ± of a mean is the standard error over the seeds, and that of a difference combines the two. $G_P$ is the estimate of `mdir check` at the input cell (50.1 nm³; the runs sample 48.4 nm³, so their own gain is 3.5% larger):

| $\Delta t$, $N_P$ | $\tau_P$ (ps) | $G_P$ | $\langle T\rangle$, `TROTTER` (K) | $\langle T\rangle$, `EXACT` (K) | Difference (K) | $\langle V\rangle$, relative difference |
|---|---|---|---|---|---|---|
| 1 fs, 50 | 1 | 1.219 | 302.64 ± 0.13 | 300.47 ± 0.09 | +2.17 ± 0.15 | +0.67 ± 0.02% |
| 1 fs, 50 | 1.2 | 1.016 | 300.70 ± 0.04 | 300.30 ± 0.09 | +0.40 ± 0.10 | +0.03 ± 0.06% |
| 1 fs, 50 | 1.5 | 0.813 | 300.29 ± 0.05 | 300.13 ± 0.05 | +0.16 ± 0.07 | −0.03 ± 0.02% |
| 1 fs, 50 | 2 | 0.610 | 300.16 ± 0.09 | 300.07 ± 0.07 | +0.09 ± 0.11 | −0.09 ± 0.06% |
| 1 fs, 50 | 4 | 0.305 | 300.15 ± 0.10 | 300.01 ± 0.07 | +0.13 ± 0.12 | −0.06 ± 0.08% |
| 0.5 fs, 100 | 1 | 1.219 | 300.55 ± 0.05 | 300.40 ± 0.09 | +0.15 ± 0.11 | +0.13 ± 0.06% |
| 0.5 fs, 50 | 1 | 0.610 | 300.17 ± 0.10 | 300.15 ± 0.11 | +0.03 ± 0.14 | +0.06 ± 0.04% |
| 0.5 fs, 50 | 2 | 0.305 | 300.04 ± 0.08 | 300.04 ± 0.06 | +0.00 ± 0.10 | −0.00 ± 0.04% |
| 0.5 fs, 50 | 4 | 0.152 | 300.02 ± 0.07 | 299.99 ± 0.10 | +0.03 ± 0.12 | −0.02 ± 0.05% |

Two runs without a strain (a compressibility of $10^{-12}$ /atm, 500 ps) give 299.95 ± 0.11 K.

At 1 fs no difference between the two counts is resolved at $G_P \le 0.61$. The Trotter steps are warmer by 0.16 ± 0.07 K at 0.81 and by 0.40 ± 0.10 K at 1.02, and by 2.2 K, with a 0.67% larger volume, at 1.22. At 0.5 fs the same $G_P$ of 1.22 gives 0.15 ± 0.11 K, so $G_P$ alone does not set the bias. The bias grows with the step, and the limits are those of the step of 1 fs. The exact steps are above the runs without a strain by 0.12 ± 0.13 K at 0.61 and 0.18 ± 0.12 K at 0.81, which are not resolved, and by 0.35 ± 0.14 K at 1.02 and 0.52 ± 0.14 K at 1.22. On the protein–DNA input of #1084 they heated at $1.3$ times a gain that they held, and ran away at twice it.

The limits are $G_\text{T}^\star = 0.5$ for the Trotter steps and $G_\text{E}^\star = 1.0$ for the exact ones. $G_\text{T}^\star$ is 1.6 times below the smallest gain with a resolved bias (0.81) and 1.2 times below the largest without one (0.61). `AUTO` takes `TROTTER` at $G_P \le G_\text{T}^\star$ and `EXACT` above it.

With constraints, the bonds of hydrogen and the waters are gone from the sum. JAC NPT gives $G_P = 0.074$ at the settings of the suite (2 fs, $\tau_P$ 2 ps, $N_P = 25$), and 0.149 at 4 fs. Factor IX gives 0.046, Cellulose 0.152, and the protein–DNA system of #1073 0.239 (2 fs, $\tau_P$ 1 ps, $N_P = 50$). Without constraints that system gives 1.339. On JAC, three seeds of 1 ns per count, the 100 ps at the start left out, show no difference. At the settings of the suite $\langle T\rangle$ differs by −0.01 ± 0.04 K and $\langle V\rangle$ by +0.01 ± 0.03%. At $\tau_P$ = 0.33 ps, $G_P = 0.451$ just below the limit, the differences are +0.02 ± 0.01 K and +0.01 ± 0.03%. On these inputs `AUTO` therefore builds the program of `TROTTER`: `mdir emit` of the four NPT systems of the suite and of the protein–DNA system with constraints is byte for byte that of `work = "TROTTER"`, and their rates are within 0.2% of those of `main` (JAC NPT, about 1,400 ns/day, and the protein–DNA system, about 730 ns/day, on an RTX 4090, two jobs of two runs each). `mdir check` and the log give the estimate and warn above each limit. They diagnose and do not refuse: the warning names constraints, a longer `time_constant`, a shorter `time_step` or `interval`, and, under a Trotter count, `work = "EXACT"`.

**Schedule.** A period is $N_P - 2$ plain steps, a step that computes the
virial (whose pressure gives $\mu$), and the Trotter step, followed by
the removal of the motion of the center of mass and the thermostat. With
$N_P = 1$ the pressure is that of the previous step, kept in memory and
in checkpoints. Leapfrog with a barostat couples $\mathbf v_{n+1}$ and
stores $\mathbf v' - h\mathbf a'$.

**Intervals of the couplings** (D479, #1075).
$N_T$, $N_P$, and the interval $N_C$ of the removal of the motion of the
center of mass may differ. The schedule then closes a period every
$N_g = \gcd(N_T, N_P, N_C)$ steps, over those that are not 0, and at the
end of the closing step that completes step $n$ of the run, counted from
its first step, the couplings whose interval divides $n$ act in the order
above: the removal, whose $K_\text{cm}$ goes to the bath; the thermostat,
on the kinetic energy that the removal of this step left, $K_T -
K_\text{cm}$ with $K_\text{cm} = 0$ where there was no removal; the
barostat, from the pressure of the state at the end of the step (without
the motion of the center of mass whenever $N_C > 0$), on the velocities
that the other two left. With $N_T = N_P = N_C$ these are the operations
of before in the same order, and the program is the same.

Each coupling keeps its own interval in its constants: the thermostat
solves the equation of [[Bussi2007]](references.md#bussi2007) over $N_T\Delta t$,
$c = e^{-N_T\Delta t/\tau_T}$, and the barostat takes $f = \beta_T
N_P\Delta t/\tau_P$. Why a schedule of different intervals samples the
same ensemble: each coupling is a map $\mathcal C$ of the state, random or
not, whose action leaves the stationary density of the ensemble invariant
to the order of the integrator, $\int \rho(\mathbf z)\,
p_{\mathcal C}(\mathbf z\to\mathbf z')\,d\mathbf z = \rho(\mathbf z')$:
the factor $\alpha$ of the thermostat draws $K'$ from the distribution of
the kinetic energy at $T_0$ given $K_t$ and the decay $c$ of its interval,
the removal of the motion of the center of mass projects onto the
subspace of zero momentum, on which the $N_f$ that the log counts are
defined, and the strain of the barostat is the step of a Langevin equation
for $\ln V$ whose stationary density is $\propto V^Ne^{-(P_0V+F)/k_BT}$
over its interval. A composition of maps that each leave $\rho$ invariant
leaves it invariant, whatever their order and the steps at which each
acts. The schedule changes the correlation times, not the ensemble; the
conserved energy adds what each coupling takes or gives. The Trotter
closing steps scale within the drift of the step after the one whose
pressure gives the strain (D92); they end every period of the schedule,
so they require $N_P = N_g > 1$, and `AUTO` takes `EXACT` where
$N_P \ne N_g$. A run continued from a checkpoint counts $n$ from its own
first step, so `checkpoint_interval` is a multiple of
$N_L = \mathrm{lcm}(N_T, N_P, N_C)$ as well. The measurements are in the
decision.

**Restraints.** A positional restraint $k\lVert\mathbf x - \mathbf
x^\text{ref}\rVert^2$ depends on where its reference is when the cell
changes. MDIR writes the reference as a center that scales with the cell
and an offset that does not, $\mathbf x^\text{ref} = \mathbf m_0 \odot
\mathbf x^\text{c} + \mathbf o$, $\mathbf m_0 = \mathbf L\oslash\mathbf L_0$ the
edges of the cell over those of the file of coordinates (D124). By default $\mathbf x^\text{c}$ is the mean of the
references of the restrained particles, so that a restrained solute keeps
its shape; for restraints spread through the cell, such as the phosphorus
atoms of a bilayer, each reference is its own center with no offset and
follows the cell as the positions do (the options `com` and `all` of
`refcoord-scaling` in GROMACS
[[GromacsManual2025]](references.md#gromacsmanual2025)). The virial is the
derivative of the energy when the positions and the centers scale,
$\mathrm{diag}\,\sum -2k\,\mathbf d \odot (\mathbf d + \mathbf o)$
with $\mathbf d = \mathbf x - \mathbf x^\text{ref}$, as the next paragraphs
derive. Scaling every
reference about the origin shrank those of ubiquitin with a cell that had
become 0.926 of the file's, and the restraints, pushing the protein
outward, held the cell 2.3% larger than a run without them; scaled about
their center, the two agree within the noise (196,262 ± 580 and 196,293 ±
658 Å³).

**The pressure in statistical mechanics.** For $N$ particles in a cell of
edges $\mathbf L$ at temperature $T$, the canonical partition function is
$Z = (N!\,h^{3N})^{-1}\int d\mathbf p\int_{V^N} d\mathbf x\,e^{-(K +
U)/k_BT}$, the free energy $F = -k_BT\ln Z$, and the pressure of axis $a$
the derivative of $F$ with respect to the strain of that axis,
$\varepsilon_a = \ln L_a$, the other edges held: $P_{aa}V = -\partial
F/\partial\varepsilon_a$, and $P = \tfrac13\sum_a P_{aa} = -\partial
F/\partial V$. The domain of the integral depends on $\mathbf L$; the
coordinates in the frame of the cell, $\mathbf u_i = \mathbf x_i\oslash
\mathbf L \in [0, 1)^3$, remove that dependence and bring the Jacobian
$V^N$:

$$
Z = \frac{V^N}{N!\,h^{3N}}\int d\mathbf p\int d\mathbf u\;
e^{-\left(K + U(\mathbf L\odot\mathbf u,\ \mathbf L)\right)/k_BT},
$$

where $U$ is written with its explicit dependence on the cell. Since
$\partial V/\partial\varepsilon_a = V$,

$$
P_{aa}V = Nk_BT + \langle\mathsf W_{aa}\rangle,
\qquad
\mathsf W_{aa} = -\frac{\partial U}{\partial\varepsilon_a}\bigg|_{\mathbf u}
= \sum_i x_{ia}F_{ia} - L_a\frac{\partial U}{\partial L_a}\bigg|_{\mathbf x},
$$

and with $Nk_BT = \langle 2K_a\rangle$ by equipartition, $P_{aa} =
\langle 2K_a + \mathsf W_{aa}\rangle/V$, whose value at a step the barostat
takes (with the constant $c$ of the units and the terms $C/V$)
[[AllenTildesley2017]](references.md#allentildesley2017). The virial is
therefore the derivative of the energy along one path in configuration
space, the scaling of the positions with the cell about the origin, and
that is the path a step of the barostat takes (D72); its sign is that of
Section 6.5. A term of displacements in the minimum image, such as a pair,
a bond, or an angle, depends on $\mathbf L$ only through the images, and
along the path its displacements scale as the positions do: its virial is
$\sum\mathbf d\otimes\mathbf K$ over its pairs or tuples, which has no
origin [[Louwerse2006]](references.md#louwerse2006); the reciprocal sum of
Ewald depends on $\mathbf L$ explicitly and gives its own (Section 5). When
the constraints keep groups rigid, the integral runs over the centers of
mass $\mathbf X_g = \mathbf L\odot\mathbf U_g$ and the internal
coordinates of the groups, which do not scale; the virial is then that of
the groups, $\sum_g X_{ga}F_{ga}$ with the explicit derivative, as the
work of a scaling above takes it, and the kinetic part is that of the
centers, which the pressure of a step replaces by the kinetic energy of
the particles and the virial of the constraints, equal to it in the mean.
Stochastic cell rescaling samples, in these coordinates, the distribution
at constant pressure, $\propto V^N e^{-(P_0V + K + U)/k_BT}$
[[Bernetti2020]](references.md#bernetti2020).

**Terms fixed in space or in the frame of the cell.** A term of
displacements has no origin; a term of the absolute positions has one,
and its virial depends on how the term follows the scaling, its explicit
dependence on $\mathbf L$ in the formula above (D154). A term $U =
\sum_i k(\mathbf x_i)$ fixed in space (`scaling = "NONE"` in
`[[energy.external]]`) has none, and its virial is $\sum_i\mathbf
x_i\otimes\mathbf F_i$: the cell scales about the origin of the
coordinates, and the work against the term does too. Translating the
system by $\boldsymbol\delta$ changes that virial by $\boldsymbol\delta\otimes\sum_i\mathbf
F_i$, which vanishes when the term exerts no net force, as a uniform field
$-q_iEx_{ia}$ on neutral molecules that scale with their centers. A term
in the frame of the cell (`scaling = "CELL"`) takes its positions as
$\mathbf x\odot\mathbf L_0\oslash\mathbf L = \mathbf L_0\odot\mathbf u$,
with $\mathbf L_0$ the cell of the input: it does not change along the
path, the derivative from the cell cancels that from the positions, and
its virial is zero, but for $-\sum_g\sum_{j\in g}(\mathbf x_j - \mathbf
X_g)\otimes\mathbf F_j$ of the members of rigid groups, which scale with
their centers. A wall at a fraction of the cell follows it so; a uniform
field should not, since in the frame of the cell its strength would
change as $L_a/L_{0a}$, so a run at constant pressure must say which. A
positional restraint is the case of a reference that moves: with
$\mathbf x^\text{ref} = \mathbf m_0\odot\mathbf x^\text{c} + \mathbf o$, the
explicit derivative gives $\mathsf W_{aa} = \sum_i(x_{ia} -
m_{0a}x^\text{c}_a)F_{ia}$, the displacement from the reference plus the offset,
which is the form above. Table 6.4 sums up the cases.

*Table 6.4. How a term of the absolute positions follows the scaling of
the cell, and its virial; the forces $\mathbf F_i$ are those of the term,
and members of rigid groups take $\mathbf X_g$ in place of $\mathbf x_i$.*

| Frame of the term | Moves with the cell | $\mathsf W$ | In MDIR | `refcoord-scaling` of GROMACS |
|---|---|---|---|---|
| Fixed in space | Nothing | $\sum_i\mathbf x_i\otimes\mathbf F_i$, about the origin | `[[energy.external]]`, `scaling = "NONE"` | `no` |
| A center scales, offsets do not | The center $\mathbf x^\text{c}$ | $\mathrm{diag}\,\sum_i(\mathbf x_i - \mathbf m_0\odot\mathbf x^\text{c})\odot\mathbf F_i$ | restraints, `reference_scaling = "CENTER"` | `com` |
| Each reference scales | Every reference | $\mathrm{diag}\,\sum_i\mathbf d_i\odot\mathbf F_i$ | restraints, `reference_scaling = "ALL"` | `all` |
| The whole frame scales | $\mathbf x\odot\mathbf L_0\oslash\mathbf L$ | $0$ | `[[energy.external]]`, `scaling = "CELL"` | — |

Differentiation computes the two parts from the IR: the derivative of a
sum over particles with respect to the positions it reads, and, where its
kernel reads the edges of the cell (`md_exec.cell_edges`), the derivative
with respect to them, $-\sum_i\partial k/\partial L_a\,L_a$ on the
diagonal, the edges being an input of their own (Section 3.3). On the
dipeptide of the tests, three terms fixed in space add to the diagonal of
the virial the $\sum_i x_{ia}F_{ia}$ of an independent computation in
Python, on a CPU and on a GPU in double precision, and in the frame of the
cell they leave it as it is. At constant pressure (its waters flexible,
0.5 fs, 1 atm, $\tau_P$ = 2 ps, 4000 steps, the Trotter count), a field
of 5 kcal/mol/Å/e on the water and three wells fixed in space change the
conserved energy by $+6.27$ kcal/mol, against $+4.86$ without them and
$+18.01$ with their virial left out, the count of the work then missing
it (D154).

## 6.5 What the log reports

$K$ is the kinetic energy of $\mathbf v_{n+1}$, and $K_\text{half}$ the
mean of those of the velocities of the half steps before and after it. The
log corrects the estimates of the temperature and the pressure for the
velocity of the integer step [[Jung2018]](references.md#jung2018)
[[Jung2019]](references.md#jung2019): $K_T = \tfrac13K +
\tfrac23K_\text{half}$, the optimal estimate of [[Jung2019]](references.md#jung2019),
$N_fk_BT = \tfrac43K_\text{half} + \tfrac23K$, which the thermostats
control (Section 6.3), and $K_P = K_{\text{half},g}$, that of the centers
of the groups of Section 6.4.
Without constraints velocity Verlet gives $K_\text{half} = K +
\tfrac{\Delta t^2}{8}\sum_i\lVert\mathbf F_i\rVert^2/m_i$ exactly. With
constraints the two halves of a step receive different impulses of the
constraints, and the steps of the rows measure $K_\text{half}$ from the
chord velocities $(\mathbf x_{n+2} - \mathbf x_{n+1})/\Delta t$ and
$(\mathbf x_{n+1} - \mathbf x_n)/\Delta t$, the velocities after the
constraints of the positions: after its second half kick, the step takes
the first half of the next as that step will, without changing the state
(D203). Under g-BAOAB the two half steps are the drifts of the A around
the end of the step, each of $\Delta t/2$: that of the step, and that of
the next without its noise, which comes after it (D265).
Under Langevin dynamics the log's temperature is that of $K_\text{half}$
rather than of $K_T$: the friction and the noise act on the velocities of
the middle of the step, between the drifts, and BAOAB samples those at
the temperature of the bath where it samples the configurations
[[Leimkuhler2013]](references.md#leimkuhler2013), while $K$ of the end of
the step reads low by the term of the harmonic argument of Section 6.3.
On the bilayer of `examples/popc-bilayer` at 303 K, $T_\text{half}$ of the
lipids and of the water was 303.1 and 302.9 K at 2 fs, and 303.7 and
302.9 K at 4 fs with repartitioned hydrogen masses, where the optimal estimate read 299.2
and 302.3 K, and 293.4 and 300.5 K.
The estimate is accurate as an equilibrium mean,
with constraints when the half-step velocities include the corrections of
the constraints of the positions. The row of step 0 with constraints takes
$K$ for the temperature; the pressure needs no measurement there. With rigid waters, a run ends with $T$ of the solvent, the
waters of SETTLE with 6 degrees of freedom each, and of the solute, the
rest, each with its share of the three of the center of mass, as means
over the rows: the check of the hot-solvent/cold-solute problem
[[Lingenheil2008]](references.md#lingenheil2008). Then

$$
T = \frac{2K_T}{N_fk_B},
\qquad
P = \frac{2K_P + \mathrm{tr}\,\mathsf W_g}{3V},
\qquad
\mathsf W = \sum\mathbf d\otimes\mathbf K + \mathsf W_\text{tuples} + \mathsf W_\text{rec} + \mathsf W_c + \dots,
$$

with $\mathsf W_g$ the virial $\mathsf W$ of the forces less
$\sum_g\sum_{i\in g}(\mathbf x_i - \mathbf X_g)\otimes\mathbf F_i$ over
the rigid groups, which the log's column `VIRIAL` reports, and the sign of
$\mathsf W$ that of $\sum_i\mathbf x_i\otimes\mathbf F_i$:
positive for repulsion. $\mathsf W$ includes the virials of the
virtual sites, of the restraints and the terms of
the absolute positions (Section 6.4), of the dispersion
correction ($6E_\text{disp}$), and of the neutralizing background
($3E_Q$). The total energy is $U + K$; the conserved energy is the total
plus what the bath has taken, defined below. At the start the log gives the diagonal of
$\mathsf W$ without the virials of the constraints, which other programs
give for the same positions; at the end of a run with semi-isotropic
coupling, the means of the pressures of x and y and of z that the
barostat took and of their difference, with errors from blocks of 100
periods (D119).

**What is conserved.** With a thermostat or a barostat neither the total
energy nor the enthalpy $U + K + P_0V$ is a constant of the motion: the
couplings exchange energy with the bath, and in the ensembles they sample
both fluctuate. The conserved
energy of the log is a count instead,

$$
\tilde H_n = U_n + K_n + E_{\text{bath},n},
\qquad
E_{\text{bath},n} = -\sum_{\text{couplings before step } n}\Delta E_\text{sys},
$$

where each coupling, a change of the state that the step of Section 6.1
does not make, gives the system the energy $\Delta E_\text{sys}$, which
the run counts when the coupling acts and gives to the bath. A rescaling
of the velocities gives $-K_\text{cm} - (1 - \alpha^2)K_t$, counted
exactly (Section 6.3); with a Nosé–Hoover chain the bath takes the change
of the chain's energy, and $\tilde H$ is $H'$ less its start; a scaling of
the cell gives the $\Delta E_\text{sys}$ of its `work`, exact with
`EXACT`, to second order in the strain with `TROTTER`, and to first with
`FIRST_ORDER` (Section 6.4). The random numbers, $T_0$, and $P_0$ enter
only through the state they produce, so $\tilde H$ would stay at its
start to rounding if the steps between couplings conserved $U + K$ and
every count were exact. Its change over a run is the sum of two errors:
that of the integration of Hamilton's equations between the couplings,
of order $\Delta t^2$ for a correct step (Table 9.2) and drifting with
the precision of the forces, the cutoffs, and the neighbor structures
(Section 7.3); and that of the counts of the work of the scalings (D92,
D116). It is the check that the total energy gives in NVE, carried over
to the coupled ensembles, and not a law of physics: its drift reports a
defect of the integration or of a count, not heat exchanged with the
bath. Nor does it test the ensemble: a thermostat at a wrong $T_0$ or a
barostat at a wrong $P_0$ leaves $\tilde H$ as flat as the right ones,
and the distributions are tested apart (Section 9.5). It is not the
effective energy of [[Bernetti2020]](references.md#bernetti2020)
(Section II C) either, whose drift is the work that the integrator does
on the system and measures how far it breaks detailed balance with
respect to $e^{-(K + U + P_0V)/k_BT}$: there the barostat contributes the
acceptance of its move of the cell in smart Monte Carlo, with $P_0\Delta
V$ and the probabilities of the move of $\lambda$ forward and back. The
count above leaves that term out. It takes the change of $U + K$ that a
scaling makes, whatever the strain was, and so does not see the error of
the step of Euler and Maruyama in $\lambda$, which $f$ sets; with the
`EXACT` count $\tilde H$ stayed within $3\times10^{-7}\,k_BT$ per
step of zero on the mixture of Section 6.4. Without a
barostat the two agree: the rescaling of the thermostat solves its
equation exactly [[Bussi2007]](references.md#bussi2007), and the drift
of either is that of the steps between couplings. That paper also notes
that its drift may overstate the errors of the sampled configurations,
since detailed balance is sufficient but not necessary. Langevin dynamics
exchanges energy with the bath in every step, through its friction and
noise, which the run does not count; its log has no conserved energy
(Section 6.3).

## 6.6 Random numbers

The thermostat and the barostat draw from Philox 4×32-10
[[Salmon2011]](references.md#salmon2011), a counter-based generator, on the host: the key is the
seed, the counter is $(\text{step}, 0, 2^{24}\,\text{stream} + \text{block})$, with stream 0 for the
thermostat and 1 for the barostat, and the step is that of the end of the
period. A uniform number is $(\lfloor w/2^{11}\rfloor + \tfrac12)\,2^{-53}$
from 64 bits $w$, and a normal number is the cosine branch of Box–Muller
[[BoxMuller1958]](references.md#boxmuller1958). A draw depends only on the seed, the stream, and the
step, so a run continued from a checkpoint draws what the uninterrupted
run would have drawn, which makes restarts bitwise. Langevin dynamics
draws in the kernel of the step, with Philox emitted as operations of the
IR: one block of four words for each particle and step, the counter
$(\text{step}, \text{particle}, 2^{25})$ (stream 2) with the number of the
particle in the input and the step from a counter that each step advances,
the words $w$ made uniform as $(w + \tfrac12)\,2^{-32}$, and both branches
of Box–Muller of two pairs, of which three numbers are taken. In double
precision this arithmetic is binary64 and agrees with the generator of the
host to the last bit.

In mixed and single precision the uniforms and the transform are binary32
(D[noise-f32]). Rounding $(w+\tfrac12)\,2^{-32}$ to the nearest binary32
number gives 1 for the 128 largest words, and then a deviate of 0. MDIR
instead rounds toward zero, and computes the result exactly:
$$u = \mathrm{RD}_{32}\big((w+\tfrac12)\,2^{-32}\big) =
\begin{cases}(w+\tfrac12)\,2^{-32}, & w < 2^{23},\\
\lfloor w/2^s\rfloor\,2^{s-32},\quad s = \lfloor\log_2 w\rfloor - 23, & w \ge 2^{23}.\end{cases}$$
Below $2^{23}$, $w + \tfrac12$ has at most 24 significant bits. Above, the
24 leading bits of $2w+1$ are those of $w$, so rounding toward zero clears
the $s$ low bits of $w$; the conversion to binary32 is then exact. Hence
$2^{-33} \le u \le 1 - 2^{-24}$. The radius $\sqrt{-2\ln u}$ is at
most $\sqrt{66\ln 2} = 6.76$, the bound of binary64, and at least
$3.45\times10^{-4}$, so no deviate is 0. Each binary32 value
$v \ge 2^{-9}$ is taken with probability $\mathrm{ulp}_{32}(v)$, so the
cells of the binary64 uniform are merged, not moved.

Because the radius and the angle come from different words, the moments
of the discrete deviate factor as $E[z^n] = E[r^n]\,E[\cos^n\theta]$
over the $2^{32}$ words of each, and $P(\lvert z\rvert > t)$ is a sum
over the angle words of the count of radius words with
$u < e^{-t^2/(2\cos^2\theta)}$. Both are exact. The binary32 and binary64
deviates agree in variance and kurtosis within $10^{-6}$, and in the tail
frequencies at 3 to 6σ within $2\times10^{-7}$ relative (D[noise-f32]).
The logarithm, sine, and cosine are the accurate binary32 functions
(1 and 2 ulp on a device [[CUDAGuideMath]](references.md#cudaguidemath)), not the intrinsics, whose absolute error of
$2^{-21.4}$ near $u = 1$ exceeds $-\ln u$. Initial velocities
are drawn from a Maxwell–Boltzmann distribution with xoshiro256**
[[Blackman2021]](references.md#blackman2021), their components along the constraints and the motion
of the center of mass removed, and scaled to $\tfrac12N_fk_BT$.

## 6.7 Minimization

`[minimize]` in place of `[dynamics]` lowers the potential energy by
steepest descent in the metric of the masses, on the surface of the
constraints (D73). The direction is the acceleration with its parts along
the constraints taken off, $\mathbf g = \mathcal P_{\mathbf x}(\mathbf F/m)$, where $\mathcal P_{\mathbf x}$ is the
projection that RATTLE applies to velocities at the current positions (Section 6.1) and
$\mathbf g_i = 0$ for a virtual site. Weighting by the masses is what keeps
the step downhill once SETTLE and SHAKE, which weigh the particles by
their masses, take the groups back to their shapes: without it the steps
went uphill after 50 steps on the target of D65, and the step size fell
to 0. A trial of step length $\ell$ is

$$
\mathbf x' = \mathcal C\!\left(\mathbf x + \ell\,\frac{\mathbf g}{\lVert\mathbf g\rVert_{16}}\right),
\qquad
\lVert\mathbf g\rVert_{16} = r\Big(\sum_i \big(\lVert\mathbf g_i\rVert/r\big)^{16}\Big)^{1/16},
$$

with $r$ the root mean square of the $\lVert\mathbf g_i\rVert$, $\mathcal C$ the
constraints applied from $\mathbf x$, and the sites placed again. Since
$\lVert\mathbf g\rVert_{16} \ge \max_i\lVert\mathbf g_i\rVert$, no particle
moves farther than $\ell$, and no reduction to a maximum is needed. A trial
that lowers the energy is taken and $\ell$ grows by a factor 1.2, to at most
0.1 Å (D260); otherwise $\mathbf x$ stays and $\ell$ shrinks by a factor 0.2. The
choice is a select of each particle, so each field keeps its own storage.
A step is one `dyn.step @descend`, which evaluates the energy and the
forces once.

**A trial that the constraints do not take back** (D259).
The direction is tangent to the surface of the constraints, so $\mathcal C$ moves
a trial by a change of second order in $\ell$; but with $\ell$ near 1 Å,
the cap before D260, or a long first step, a group with a large $\lVert\mathbf g_i\rVert$ turns by tens of
degrees, beyond what SETTLE and M-SHAKE solve. For one bond of length
$d_k$ moved across itself, the projection along the old bond of Section
6.2 has a solution only if the move is no longer than $d_k$, 0.87 Å for
the O–H of OPC; in double precision the cosines of the angles of SETTLE
become square roots of negative numbers. Such a trial is not a point of the surface, and its
energy is not that of the minimization: a torn water has no energy of its
own, since its bonds are constraints, and its energy was lower. Taken, it
left the surface, and every later trial carried the change that takes the
group back, which does not shrink with $\ell$ (as the start of D120 did);
$\ell$ shrank to 0. On 103,292 OPC waters on a GPU this happened within
240 steps in mixed precision in each of four runs, and in double precision
SETTLE gave positions that are not numbers, which stopped the run at a
build of the neighbor structure. A trial is therefore taken only if every
constrained bond $\mathbf r_k$ of SETTLE and SHAKE meets
$\big\lvert\lVert\mathbf r_k\rVert^2/d_k^2 - 1\big\rvert \le 10^{-8}$ in
double precision and $\le 10^{-4}$ below it, a comparison that fails for
a number that is not one; below double precision the
lengths of intact waters in a cell of 150 Å, stored in f32, are off by up
to $4\times10^{-7}$ and those of a torn water by more than $10^{-1}$. A
trial that fails it is evaluated at $\mathbf x$ instead, so that every
position the neighbor structure is built from is a number, and is given
the energy $+\infty$, so that $\ell$ shrinks as for a trial that raises
the energy. Steepest descent with constraints by GROMACS likewise counts a
step whose constraints fail as one that is not taken
[[Abraham2015]](references.md#abraham2015).

**The cap of the step** (D260). With the test above a long
trial is safe but wasted: near a cap of 1 Å many trials fail it, and each
failure shrinks $\ell$ by 0.2. The cap is therefore 0.1 Å. On the boxes of
103,292 and 31,808 OPC waters on a GPU in mixed precision, the largest
force fell below 5 kcal/mol/Å first at step 500 and 700 with a cap of
0.1 Å, 2400 and 800 with 0.3 Å, and 3300 and 1600 with 1 Å, while the
energies after 5000 steps agree within 0.03%.

**The start** (D120). The positions of the file are first taken onto the
surface of the constraints, by SETTLE (M-SHAKE below double precision) and
SHAKE with themselves as the reference, and the sites are placed again,
before the first evaluation. From positions off the surface, every trial
carries besides the step the change that takes the groups to their shapes,
which does not shrink with $\ell$. A bilayer of 126 POPC of Lipid21
[[Dickson2022]](references.md#dickson2022) in TIP3P built by PACKMOL
[[Martinez2009]](references.md#martinez2009) had bonds of hydrogen up to 0.021 Å off their lengths and
hydrogens of different lipids 0.13 Å apart; that change brought one such
pair from 0.128 to 0.097 Å, raising the Lennard-Jones energy by
$5.6\times10^{15}$ kcal/mol, so no trial was ever taken and $\ell$ shrank to
0. Taken onto the surface first, the bilayer went from $1.05\times10^{16}$
to $-85{,}425$ kcal/mol in 5000 steps (`minimize-clash.test` runs four of
its lipids, from $2.9\times10^{15}$ to $-551$ kcal/mol in 200 steps). On
the target of D65 (`minimize.test`), whose bonds of hydrogen from tleap
are also off their lengths, the energy at the start is $-5348.8659$
kcal/mol on the surface rather than $-5348.4328$ off it.

The log gives the potential energy, the root mean square and the largest
of the forces $m\mathbf g$ over the particles with mass, in kcal/mol/Å, and
$\ell$. A minimization ends with a checkpoint of the positions and zero
velocities; a run that reads it begins anew at step 0, with drawn
velocities. In mixed precision the forces are rounded to about $10^{-5}$ of
their size, which bounds how far a minimization can go.

**Convergence** (D219). A minimum of $U$ on the surface of
the constraints is a stationary point on it: the gradient has no part
along the surface. With the constraints $\chi_k(\mathbf x) = 0$ and their
Lagrange multipliers $\Lambda_k$, the first-order condition of a minimum
under equality constraints is $\mathbf F + \sum_k \Lambda_k\nabla\chi_k = 0$
for some $\Lambda_k$ [[NocedalWright2006]](references.md#nocedalwright2006), that is, the force has no part
that the constraints do not take up, $\mathcal P_{\mathbf x}(\mathbf F/m) = \mathbf g = 0$.
Steepest descent approaches such a point only asymptotically, so a
minimization with `force_tolerance` $F_\text{tol}$ stops at the first row
of the log at which

$$
\max_i\,\lVert m_i\mathbf g_i\rVert < F_\text{tol},
$$

the largest force that the log prints, or after its steps. The largest
force bounds the others: the root mean square over the $N'$ particles with
mass is at most it, and the norm over all of them at most $\sqrt{N'}$
times it. A test on the root mean square, or on the norm, can pass while
one strained residue in a box of water is far from the minimum, or, for
the norm, fail for a converged system only because it is large; a test on
the maximum means the same at every size. GROMACS's `emtol` is a tolerance
on the largest force as well [[GromacsManual2025]](references.md#gromacsmanual2025); OpenMM 8.6's minimizer
takes the root mean square of the force components.

A scale for $F_\text{tol}$ follows from the canonical distribution. Near
the minimum, a harmonic mode $U = \tfrac12k_\text{h}x^2$ at temperature $T$
has $p(x) \propto e^{-k_\text{h}x^2/2k_BT}$, so
$\langle x^2\rangle = k_BT/k_\text{h}$, and its force $-k_\text{h}x$ has
$\langle F^2\rangle = k_\text{h}^2\langle x^2\rangle = k_\text{h}k_BT$.
Forces left by the minimization below $\sqrt{k_\text{h}k_BT}$ are smaller
than those that thermal motion in that mode brings at once; at 300 K, a
tolerance of 1 kcal/mol/Å is that thermal force for $k_\text{h} \approx
1.7$ kcal/mol/Å², and below it for every stiffer mode. A tolerance near the
rounding of the forces in mixed precision may never be met.

The host checks each row, step 0 included, where it reads the forces from
the device to write the row, so the check costs no synchronization of its
own; it keeps whether a row was below $F_\text{tol}$ and its step in a
buffer of the host, and every loop of steps, rows, and frames after that
row has no iteration (a select of the trip count). The checkpoint is
written at that step. A Python simulation (D202) checks between its parts, which end at
the same steps, and stops where `mdir run` does, since a part continues the
last to the bit (D215). On the dipeptide in water with PME, SHAKE, SETTLE,
and a restraint, rows every 10 steps and $F_\text{tol} = 15$ kcal/mol/Å,
`mdir run` and the simulation stop at step 100 in double and mixed
precision on the CPU and the GPU, the step at which the criterion applied
in NumPy to the rows of a run without the key first holds, and the run
writes the same files as one of 100 steps without the key.

**The floor of the step** (D274). The rule of
$\ell$ is a walk: a trial that lowers the energy multiplies $\ell$ by
1.2 and one that does not by 0.2. Where the decrease of a trial, about
$\ell$ times the force along the step, falls to the rounding of the
energy, or to the noise of a learned potential, trials are taken or not
at random; with probability $\tfrac12$ each, $\ln\ell$ changes by
$\tfrac12\ln1.2 + \tfrac12\ln0.2 \approx -0.7$ a trial, and $\ell$
goes to 0, after which every evaluation is at the same positions. On 81
flexible waters with an Allegro model (D272) the decrease along the stiff
O–H stretch, about $10^{-3}$ kcal/mol, met the model's spread of
$2\times10^{-4}$, and $\ell$ was 0 for the last 27,000 of 40,000 steps
(#369). The host therefore ends the minimization at the first row at
which $\ell$ has shrunk below a floor $\ell_\text{min}$ (and below its
first length), as at convergence: $\ell_\text{min} = 10^{-7}$ Å below
double precision, under the spacing of f32 at 1 Å ($1.2\times10^{-7}$
Å), in which the terms take the positions, and $10^{-11}$ Å in double,
where GROMACS ends its steepest descent from a first step of the same
0.1 Å [[Abraham2015]](references.md#abraham2015). A floor too high would
end a run that still descends; one lower costs only the trials of the
walk, about three per factor of 10. On the dipeptide with PME the least
$\ell$ of 1000 steps is $6.6\times10^{-3}$ Å in either precision; with a
plain cutoff, whose energy jumps where a pair crosses it, $\ell$ falls
below the floor at step 26 in mixed and 40 in double precision, and the
next 274 and 260 steps lower the energy by $4.3\times10^{-4}$ and 0
kcal/mol. The program has the buffer of the check whether or not
`force_tolerance` is given.

## 6.8 Alchemical free energy

`[free_energy]` defines states $\boldsymbol\lambda^{(k)}$,
$k = 0, \dots, n_\lambda - 1$, each a vector of components $\lambda_m$, and
the potential energy $U(\mathbf x;\boldsymbol\lambda)$ that couples them to
the system (D161). A run samples one state, and at every energy of the log
writes the derivatives $\partial U/\partial\lambda_m$ at its state and the
differences $U(\mathbf x;\boldsymbol\lambda^{(k)}) - U(\mathbf x;\boldsymbol\lambda)$
to every state: the inputs of the two estimators below, with which
`scripts/free-energy.py` gives the free energy between the states.

**Statistical mechanics.** The masses do not depend on $\boldsymbol\lambda$,
so the kinetic part of the canonical partition function cancels from every
ratio, and the free energy of a state is, up to a constant,

$$
F(\boldsymbol\lambda) = -k_BT\ln Z(\boldsymbol\lambda),
\qquad
Z(\boldsymbol\lambda) = \int e^{-U(\mathbf x;\boldsymbol\lambda)/k_BT}\,d\mathbf x .
$$

Differentiating under the integral gives the identity of thermodynamic
integration [[Kirkwood1935]](references.md#kirkwood1935),

$$
\frac{\partial F}{\partial\lambda_m} =
\frac{\int \partial_{\lambda_m}U\,e^{-U/k_BT}\,d\mathbf x}{Z} =
\Big\langle \frac{\partial U}{\partial\lambda_m}\Big\rangle_{\boldsymbol\lambda},
\qquad
\Delta F = \int_0^1 \sum_m \Big\langle \frac{\partial U}{\partial\lambda_m}\Big\rangle_{\boldsymbol\lambda(s)}\frac{d\lambda_m}{ds}\,ds,
$$

along any path $\boldsymbol\lambda(s)$ between two states; the script
takes the states in order as the path and the trapezoidal rule in each
component. Multiplying and dividing the integrand of $Z(\boldsymbol\lambda^{(l)})$
by $e^{-U_k/k_BT}$, with $U_k = U(\mathbf x;\boldsymbol\lambda^{(k)})$, gives
the exponential average of Zwanzig [[Zwanzig1954]](references.md#zwanzig1954),

$$
F_l - F_k = -k_BT\ln\big\langle e^{-(U_l - U_k)/k_BT}\big\rangle_k ,
$$

which needs the energies of the other states at the samples of one.
MBAR [[ShirtsChodera2008]](references.md#shirtschodera2008) combines the
samples of every state: with $N_k$ samples from state $k$, all $N$ of them
indexed by $n$, and the reduced energies $u_k(\mathbf x_n) = U_k(\mathbf x_n)/k_BT$,
the reduced free energies $f_k = F_k/k_BT$ solve

$$
f_l = -\ln\sum_{n=1}^{N}\frac{e^{-u_l(\mathbf x_n)}}{\sum_k N_k\,e^{f_k - u_k(\mathbf x_n)}},
$$

the estimator of least variance among those that weigh each sample by its
energies alone; its asymptotic covariance gives the uncertainties. Only
differences of the $u_k$ at one sample enter, so the energies of the other
states relative to that of the run suffice. At constant pressure the same
holds for the Gibbs energy, the $PV$ of a sample being the same in every
state. The samples of a state are spaced by the statistical inefficiency
of $\partial U/\partial\lambda$ along the path [[Chodera2007]](references.md#chodera2007).

**Generalized forces of constants** (D189). The identity of thermodynamic
integration does not need $\lambda$: for any constant $\xi$ of a term,
$\partial F/\partial\xi = \langle\partial U/\partial\xi\rangle$, the mean
force along $\xi$. `observe` in a term writes $\partial U/\partial\xi$ at
every energy of the log, through the same differentiation of parameters,
with no `[free_energy]` (Appendix C.7). Two flat walls fixed in space that
act only on the ions of a solution, at $z_1 < z_2$ with area $A$, measure
its osmotic pressure [[LuoRoux2010]](references.md#luoroux2010). The
water passes the walls, so the cell holds the solution between them and
pure water beyond. Moving the lower wall by $dz_1$ at constant $N$, $V$,
and $T$ moves the volume $A\,dz_1$ from the solution, at pressure $P_s$,
to the water, at $P_w$:

$$
dF = -P_s\,dV_s - P_w\,dV_w = (P_s - P_w)\,A\,dz_1 = \Pi A\,dz_1,
\qquad
\Pi = \frac{1}{2A}\Big(\Big\langle\frac{\partial U}{\partial z_1}\Big\rangle - \Big\langle\frac{\partial U}{\partial z_2}\Big\rangle\Big),
$$

the second wall giving the same with the opposite sign. With walls of
10 kcal/mol/Å² on 5 M NaCl of CHARMM in TIP3P, read through a component
of $\lambda$ before `observe` existed, MDIR gives $\Pi = 186.1 \pm 4.7$
bar over ten runs of 1 ns, against $181 \pm 9$ bar of the paper with the
same Lorentz–Berthelot ions; `observe` gives the same derivative to the
printed digits (`test/Driver/observables.test`).

The Python model takes the same selection on its terms (D232):
a pair term, a term over tuples, or a term of the positions lists the
constants $\xi$ to observe, the program evaluates the same potentials at its
steps of energy, and a simulation writes the same file through a reporter
and hands the values, $U_\text{term}$ and $\partial U/\partial\xi$, to the
script in the state of each such step. For one model the two front ends
write the same file byte for byte in the deterministic mode, on the CPU and
a GPU, in mixed and double precision (`python-observe.test`). When $\xi$ is
a tunable parameter with one entry (Section 3.6), its value is an argument
of the program's entry and not a constant of its text, so the column follows
an update without a compilation, and equals the derivative that the program
evaluates on request (D230) to round-off: the mean force along a fitted
constant is sampled at every row of the run in which it is fitted.

**The potential that the forces sample** (D210). A pair
term cut at $r_c$ without a shift has the energy $u(r)\,\Theta(r_c - r)$.
Its force within $r_c$ is $-u'(r)$, that of
$u_\text{shift} = u - u(r_c)$, and the integrator never applies the
impulse $u(r_c)\,\delta(r - r_c)$ of the step: the dynamics is that of
$U_\text{shift} = \sum u_\text{shift}$, a thermostatted run samples
$e^{-U_\text{shift}/k_BT}$ as $\Delta t\to0$, and a run at constant energy
conserves $U_\text{shift} + K$. The identities above hold for the potential
of the ensemble that is sampled, so

$$
\frac{\partial F}{\partial\theta} = \Big\langle\frac{\partial U_\text{shift}}{\partial\theta}\Big\rangle,
\qquad
\frac{\partial u_\text{shift}}{\partial\theta} = \frac{\partial u(r)}{\partial\theta} - \frac{\partial u(r_c)}{\partial\theta}\quad(r < r_c),
$$

and the exponential averages, BAR, and MBAR need $U_\text{shift}$ at every
state. The cut $U$ differs by $U - U_\text{shift} = N_\text{in}\,u(r_c;\theta)$,
which fluctuates with the configuration: its derivative would add
$\langle N_\text{in}\rangle\,\partial_\theta u(r_c)$ to the mean force, and
$\partial_\theta u(r_c)\,\mathrm{Cov}(O, N_\text{in})$ to the covariance of
an observable $O$ with $\partial U/\partial\theta$ that reweighting takes.
MDIR therefore writes the free-energy file and the observables file of
$U_\text{shift}$ under a plain cutoff: the topology's Lennard-Jones, pair
terms, a Coulomb cutoff, and the direct sum of PME, each pair less its
energy at $r_c$, which is what `POTENTIAL_SHIFT` computes. The log keeps
$U$, which compares with Amber programs. With the correction for the
dispersion, the files add the tail and $E_\text{sh}$ (Section 5.4): their
fluctuations stay those of the sampled potential, while their mean, with
$N_\text{in}$ replaced by its uniform estimate, is the mean-field value of
the corrected unshifted potential. A decoupled soft-core pair is shifted by
$(1-\lambda)\,u_\text{LJ}(r_c)$, the plain Lennard-Jones at $r_c$, as under
`POTENTIAL_SHIFT` and as in the free-energy kernels of GROMACS; its
soft-core energy at $r_c$ is $(1-\lambda)\,u_\text{LJ}(r_A(r_c))$, so a step
of about $\alpha_\text{sc}\lambda(\sigma/r_c)^6$ of $u(r_c)$ remains,
$1.4\times10^{-3}\lambda$ of it at $\sigma$ = 3.4 Å and $r_c$ = 9 Å: kept,
so that the shift is a constant of the pair's types as for every other
pair, and so that the two modifiers give the same files.

Validation: on the same trajectory the files under `NONE` and
`POTENTIAL_SHIFT` are equal to the last digit, with a Coulomb cutoff and with
PME, on the CPU and on a GPU in both precisions
(`test/Driver/shifted-derivatives.test`); the Coulomb cutoff's
$\partial U/\partial\lambda_\text{C}$ is the sum
$-\sum fq_iq_j(1/r - 1/r_c)$ over the decoupled pairs to $1.5\times10^{-7}$
kcal/mol, where the cut sum would be 9.536 against 0.681. Decoupling one
particle from 500 Lennard-Jones particles at 100 K, $r_c$ = 12 Å, with the
correction, gives $1.092 \pm 0.024$ kcal/mol by thermodynamic integration over 11 windows
and $1.085 \pm 0.015$ by BAR. On 200 frames of the window $\lambda = 0.5$, pmemd 26
(plain truncation and its long-range correction) gives
$\partial U/\partial\lambda$ of the cut potential and the derivative of its
correction, 0.0665 kcal/mol, the tail's: MDIR's differs from it by
$N_\text{in}\,u(r_c)$ of the frame plus the derivative of $E_\text{sh}$ to
$6.3\times10^{-5}$ kcal/mol (the printed digits of pmemd), and on average by
$(\langle N_\text{in}\rangle - N_\text{uniform})\,u(r_c)$ =
$+0.00022$ kcal/mol against $+0.00032 \pm 0.00015$ observed, small here because $g\approx1$ at
$r_c$. In the study of #140 the reweighting gradients under `NONE` now
agree with brute force: $d\langle\Pi\rangle/d\sigma' = -18.38 \pm 1.04$ bar/Å against $-17.84 \pm 0.90$ (−0.39 SE), where the cut potential gave $-21.13$ (−2.39 SE), and the same for $c$ and $\varphi$; $\partial U/\partial\sigma'$ under `NONE` equals that under `POTENTIAL_SHIFT` in all 2,960,148 rows of the 148 runs, whose trajectories are those of the earlier runs.

**Decoupling.** `couple` selects whole molecules, $a_i = 1$ for a particle
of the selection and 0 otherwise; a pair is decoupled when one particle is
in it, $c_{ij} = a_i + a_j - 2a_ia_j$. With $\lambda_\text{C}$ and
$\lambda_\text{V}$ the components `coulomb` and `vdw`, 0 for the topology
and 1 for the selection decoupled, the Lennard-Jones of a pair is

$$
\big(1 - c_{ij}\lambda_\text{V}\big)\,u_\text{LJ}(r_A),
\qquad
r_A^6 = c_{ij}\,\alpha_\text{sc}\,\sigma_{ij}^6\,\lambda_\text{V}^p + r_{ij}^6,
$$

the soft-core form of Beutler et al. [[Beutler1994]](references.md#beutler1994),
with a plain cutoff or the potential shift, the shift
$4\varepsilon_{ij}\big((\sigma_{ij}/r_c)^{12} - (\sigma_{ij}/r_c)^6\big)$
taken at the cutoff in $\sigma$ (a switch is refused until it is
validated in $r_A$): as $\lambda_\text{V} \to 1$
the decoupled pairs may overlap, and $u_\text{LJ}(r_A)$ stays finite where
$u_\text{LJ}(r)$ diverges. The charges of the selection scale,
$q_i(\lambda_\text{C}) = (1 - a_i\lambda_\text{C})\,q_i$, but the interactions
within the selection stay at full strength at every state, so that the
decoupled end state is the molecule as in vacuum beside the solvent, and
the free energy of decoupling is minus that of solvation with no leg in
vacuum. Under particle mesh Ewald (Section 5) every part takes its share:

| Part | With $\lambda_\text{C}$ |
|---|---|
| Direct sum of a pair | $(1 - c_{ij}\lambda_\text{C})\,f q_iq_j\mathrm{erfc}(\beta r)/r$ |
| Reciprocal sum | of the charges $q_i(\lambda_\text{C})$ |
| Excluded pairs | $-f q_i(\lambda_\text{C})\,q_j(\lambda_\text{C})\mathrm{erf}(\beta r)/r$ |
| Pairs within the selection that are not excluded | $+\big(1 - (1 - \lambda_\text{C})^2\big)\,f q_iq_j\mathrm{erf}(\beta r)/r$ |
| Self term, background | of the charges $q_i(\lambda_\text{C})$ and their sum |

A pair within the selection thus has $f q_iq_j\big(\mathrm{erfc}(\beta r)[r < r_c] + \mathrm{erf}(\beta r)\big)/r$
at every $\lambda_\text{C}$, its Coulomb energy within the cutoff, and its
images in the reciprocal sum vanish with the charges. With the reaction
field or a plain cutoff only the decoupled pairs scale. The correction for
the dispersion (Section 5.4) is linear in $\lambda_\text{V}$ between the
two end states, which is exact for the soft-core form, whose tail is
$(1 - \lambda_\text{V})$ times that of the Lennard-Jones. Every other
component $\lambda_m$ is a parameter `lambda_<name>` of the expressions of
`[energy]` (Section 3.3), as OpenMM's global parameters are: a restraint
switched on with $\lambda_m$, for one. At the state of the run the charges
of the reciprocal sum are a field of their own, which the host computes
once; a map over the particles in the loop of the steps (still used by
`@alchemical`) gave positions that are not numbers on a device in runs
that put the particles in order, which is open.

**Derivatives and the other states.** The potential `@energy` of the
steps holds $\boldsymbol\lambda$ of the run as constants, which the
kernels fold, so a step at $\lambda_\text{C} = \lambda_\text{V} = 0$ is
the step without `[free_energy]`. A second potential, `@alchemical`, takes
$\boldsymbol\lambda$ as arguments and holds only what depends on it: the
pairs of the neighbor structure masked by $c_{ij}$, the excluded pairs
masked by $a_ia_j$, the pairs within the selection, the reciprocal sum,
and the terms whose expressions take a component. At every energy the
loop of the run evaluates it with `request [derivative(m), ...]` at the
state of the run and with `request [energy]` at every state, in an
`scf.for` over a table of the states, so that its kernels are compiled
once; the host adds the constant terms at the volume of the cell. The
masks keep the differences relative to the size of the perturbation
rather than of the whole energy, but for the reciprocal sum, whose energy
at each state is computed whole. The derivatives are those of Section 3.3:
of the kernels of the sums, and of the reciprocal sum by the identity of
its quadratic form,

$$
\frac{dE_\text{rec}}{d\theta} = \frac{E_\text{rec}(\mathbf q + \boldsymbol\delta) - E_\text{rec}(\mathbf q - \boldsymbol\delta)}{2},
\qquad \boldsymbol\delta = \frac{\partial\mathbf q}{\partial\theta},
$$

exact for $E_\text{rec}(\mathbf q) = \tfrac12\mathbf q^\mathsf T A\,\mathbf q$
with $A$ symmetric. The constant terms have their derivatives in closed
form: the self term and the background are quadratic in
$\lambda_\text{C}$, the correction for the dispersion linear in
$\lambda_\text{V}$. The tail of a pair term in $\boldsymbol\lambda$ or
in an observed constant $\xi$ (Section 5.4) is evaluated at each state
and differentiated on the host, and scales as $1/V$ like the correction.

**Validation** (`free-energy-openmm.test`, `free-energy-differences.test`,
`free-energy-identity.test`, each with a `-gpu` twin). Ethanol
(GAFF2, AM1-BCC) in 467 TIP3P waters, at the coordinates of tleap, against
OpenMM 8.6.1 on its Reference platform with the same Hamiltonian: charge
offsets in its `NonbondedForce`, the pairs within the ethanol that are not
excluded as exceptions at full strength, and the Lennard-Jones of ethanol
and water in a `CustomNonbondedForce` with the same soft-core. Over six
states, $\partial U/\partial\lambda_\text{C}$, $\partial U/\partial\lambda_\text{V}$,
and the energy differences agree to $4.7\times10^{-7}$ kcal/mol, the
printed digits, with the reaction field in double precision, and to
$3.1\times10^{-5}$ in mixed precision on a device. With particle mesh
Ewald on a grid of 32 they differ by up to $2.8\times10^{-3}$ kcal/mol in
$\partial U/\partial\lambda_\text{C}$, which falls to $5\times10^{-5}$ on a
grid of 80: MDIR's B-splines are of order 4, OpenMM's of order 5. The
derivatives agree with central differences of the energies of the states
beside them to $2.9\times10^{-5}$ kcal/mol ($h = 0.01$), in the Coulomb,
the Lennard-Jones, and a component that only a bond, a term over centers,
and a term of the positions take.

**The hydration free energy of ethanol.** The same system through the 14
states of C.9 (four of the Coulomb, nine of the softened Lennard-Jones),
each 500 ps at 300 K and 1 atm from an equilibration at state 0
(minimization, 50 ps at constant volume, 200 ps at constant pressure),
Langevin dynamics with a friction of 1/ps, SETTLE and SHAKE, 2 fs, PME
with $\beta = 0.32$ Å$^{-1}$ on a grid of 32, a cutoff of 9 Å, no
correction for the dispersion, the first tenth of each run left out. The
energies that are reweighted are those of the potential that the forces
sample, the Lennard-Jones shifted to 0 at the cutoff (D210, above). The
protocol is repeated as independent sets, each with its own seeds and its
own equilibration, and each number below is the mean over the sets with
the standard error of the mean from their scatter. MDIR in mixed precision
on an RTX 3090, with stochastic cell rescaling every 10 steps (a time
constant of 2 ps) and B-splines of order 4, gives by MBAR
$\Delta G = 2.47 \pm 0.03$ kcal/mol from the coupled to the decoupled
state, $-2.47$ kcal/mol of hydration, and by TI over the states
$2.73 \pm 0.02$, over 25 sets. OpenMM 8.6.1 in mixed precision on its CUDA
platform, with the same Hamiltonian and the same shifted Lennard-Jones in
its energies, a Monte Carlo barostat every 25 steps, and B-splines of
order 5, gives $2.48 \pm 0.04$ by MBAR and $2.70 \pm 0.03$ by TI, over 10
sets. The differences, OpenMM less MDIR, are $0.01 \pm 0.05$ kcal/mol by
MBAR and $-0.03 \pm 0.04$ by TI; those of the legs by MBAR are
$0.00 \pm 0.03$ (Coulomb) and $0.01 \pm 0.04$ kcal/mol
(Lennard-Jones). GROMACS 2026.3 in mixed precision on its CUDA platform,
from the same topology, with the potential shift of its cutoff for the
Lennard-Jones and for the direct sum, its `sd` integrator with a friction
of 1/ps, stochastic cell rescaling every 10 steps (a time constant of
2 ps), B-splines of order 4, and its soft-core with `sc-r-power = 6` and
`sc-power = 1`, gives $2.50 \pm 0.02$ by MBAR and $2.73 \pm 0.02$ by TI,
over 22 sets. The differences, GROMACS less MDIR, are $0.03 \pm 0.03$
kcal/mol by MBAR and $-0.01 \pm 0.03$ by TI; those of the legs by MBAR
are $0.01 \pm 0.02$ (Coulomb) and $0.01 \pm 0.03$ kcal/mol
(Lennard-Jones). GROMACS interpolates the reciprocal sum between the end
states where MDIR scales the charges, so that the states with
$0 < \lambda_\text{C} < 1$ differ between the two by
$\lambda_\text{C}(1 - \lambda_\text{C})$ times 0.006 to 0.010 kcal/mol
in four configurations; the end states of both legs are the same. Sets
made anew from the runs of one program, the run of each state taken from
a set drawn at random, have a standard deviation of 0.12 kcal/mol a set by
MBAR in each of the three programs and of 0.10 (MDIR), 0.11 (OpenMM), and
0.10 (GROMACS) by TI (150 such permutations of the 25, 10, and 22 sets);
the statistical inefficiency within one set gives 0.11 by MBAR and 0.10 by
TI; and the standard deviation of $n$ sets is itself known to
$1/\sqrt{2(n-1)}$ of its value. The distributions of the rows of the
sets and, in runs of 5 ns of states 0, 4, 9, and 13, the autocorrelation
times of the volume, of the potential energy, and of
$\partial U/\partial\lambda$, the compressibility from the fluctuation of
the volume and from its response to 300 atm, and the variance of the
kinetic energy were compared between the three programs (issue #259). TI is 0.26 kcal/mol above MBAR in MDIR
and 0.23 in OpenMM and in GROMACS: on this spacing of the Lennard-Jones TI
is biased by its curvature, which MBAR is not. For one
set of MDIR, the rows of the cut potential on the same trajectories give
0.43 kcal/mol more by MBAR than those of the shifted one,
$N_\text{in}u(r_c)$ of the pairs of the ethanol. The scripts of the
three programs are in `scripts/validation/free-energy`.

**Cost.** On JAC (23,558 particles, one water decoupled, RTX 3090, mixed
precision) a step takes 0.210 ms at a state with $\lambda_\text{C} =
\lambda_\text{V} = 0$, as without `[free_energy]` (0.211 ms): the kernels
fold the constants. At $\lambda_\text{C} = 1$, $\lambda_\text{V} = 0.5$ it
takes 0.258 ms (+23%): the flag of each particle that the pair kernel
gathers and the soft-core, written without a root, as $\sigma^6/x$. The
free-energy file every 500 steps over 14 states adds 0.007 ms a step
(3%).
