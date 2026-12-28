# A one-dimensional primitive for the finite-cutoff integrals

The reduction uses equal internal masses, equal external virtualities, and
the eight channels in `physics.py`. The cutoff satisfies $0<T<\infty$.
The construction has two distinct steps. Integration by parts gives an
implicit representation of a one-dimensional integrand. A single network
approximates the auxiliary fields and its primitive simultaneously.

## Symmetry and the reduced integrand

Write

$$
\mu=M_1^2,\qquad B=-P_1^2,\qquad
\kappa=-P^2/4,\qquad A=\kappa-B,\qquad \eta=\frac{B}{4A}.
$$

Here $P_1^2,P^2$ denote `P1P1, PP` with their original signs.
For the data in this experiment $A,B>0$ and $\mu>B/4$.
Set $s=\alpha_1+\alpha_2$, $z=\alpha_1-\alpha_2$. The two quadratic
expressions in the physical kernel become

$$
D_{\rm phys}=\mu-Bs-As^2+\kappa z^2,\qquad
R_{\rm phys}^2=As^2-\kappa z^2.
$$

These are real-arithmetic identities. In binary64, forming
`PP - P1P1 - P2P2` inside the original kernel and collecting terms
via $A$ and $\kappa$ have different rounding paths. Numerical comparisons
must allow for that difference and for rounding of the input constants.

For $a,b\in\{0,1\}$ and $m\in\{1,2\}$ the target with $n=m+1$ is

$$
I_{abm}=\int_0^T \frac{t^m}{(1+t)^{m+1}}
\int_{\alpha_1,\alpha_2\ge0,\ \alpha_1+\alpha_2\le1}
\alpha_1^a\alpha_2^b
\exp\!\left[-tD_{\rm phys}-\frac{t}{1+t}R_{\rm phys}^2\right]
\,d\alpha_1\,d\alpha_2\,dt.
$$

Use the variables and operators

$$
u=\log(1+t),\quad L=\log(1+T),\quad q=\frac{t}{1+t},\quad
h=tq=t-q,\quad g=1-\frac{q}{2},\quad
\mathcal D=q\partial_u=t\partial_t.
$$

Then $\mathcal D h=2gh$. The common exponential is

$$
K(s,z)=\exp\!\big[-\mu t+Bts+h(As^2-\kappa z^2)\big].
$$

The target uses the physical exponential on the finite interval. Its
logarithm has magnitude at most $T(\mu+B+A+\kappa)$, which is below
the clipping threshold of 500 in `physics.py` for both experimental
cutoffs. For any larger cutoff one should check that clipping remains
inactive before identifying the two problems.

All functions of $t$ below are evaluated at $t=e^u-1$. The Jacobian
from $(s,z)$ to $(\alpha_1,\alpha_2)$ has absolute value $1/2$.
The kernel is even in $z$. Folding $-s\le z\le s$ onto
$\Delta=\{0\le z\le s\le1\}$ cancels this factor and replaces the
four channel weights $1,\alpha_2,\alpha_1,\alpha_1\alpha_2$ by
$1,s/2,s/2,(s^2-z^2)/4$. Also $t^m(1+t)^{-m-1}dt=q^m\,du$.
Consequently, with

$$
H_{ij}=\int_\Delta s^i z^j K(s,z)\,ds\,dz,
$$

the six distinct targets are the integrals over $[0,L]$ of

$$
f_m(u)=q^m\left(H_{00},\quad \frac{H_{10}}2,\quad
                  \frac{H_{20}-H_{02}}4\right),\qquad m=1,2.
$$

The repeated channels follow from symmetry for every cutoff. They are
dependent observations in any evaluation across channels.

## Closing the equations without moment data

Define two families of edge fields and three vertex values

$$
\begin{aligned}
W&=K(1,0)=\exp[(B-\mu)t+Ah],\\
P&=K(1,1)=\exp[-\mu t+Bq],\qquad Q=K(0,0)=\exp[-\mu t],\\
E_j&=\frac{1}{W}\int_0^1 z^j K(1,z)\,dz
    =\int_0^1 z^j e^{-\kappa h z^2}\,dz,\qquad j=0,2,\\
C_i&=\int_0^1 s^i K(s,s)\,ds,\qquad i=0,1,2.
\end{aligned}
$$

The integrals in these definitions serve only to prove the equations.
The implementation evaluates the vertex factors from physical constants.
It receives no samples of $E,C,H$ or of the primitives. All differentiations
under the integral sign are justified by smoothness on the compact domain.

For $J(z)=e^{-\kappa h z^2}$ we have $\mathcal D J=gz\partial_z J$.
Integration by parts gives

$$
\mathcal D E_j+(j+1)gE_j=g e^{-\kappa h}.
$$

For $J(s)=K(s,s)=\exp[-\mu t+Bts-Bhs^2]$,

$$
\mathcal D J=-\mu t J+gs\partial_s J+\tfrac12 Bh s J,\qquad
2Bh sJ=BtJ-\partial_s J.
$$

Using both identities and the endpoint values $P,Q$ gives

$$
\mathcal D C_i+\big[(\mu-B/4)t+(i+1)g\big]C_i
-\frac{i}{4}C_{i-1}
=(g-1/4)P+\frac{\mathbf 1_{i=0}}{4}Q.
$$

For the interior fields,

$$
\begin{aligned}
\mathcal D K
 &=-\mu t K+g(s\partial_s+z\partial_z)K+\tfrac12 Bh s K,\\
\tfrac12 Bh s K&=\eta(\partial_s K-Bt K).
\end{aligned}
$$

The radial vector $(s,z)$ is tangent to $z=0$ and $z=s$. Its only
outgoing flux comes from $s=1$. Direct integration gives

$$
\begin{aligned}
\int_\Delta s^i z^j(s\partial_s+z\partial_z)K
 &=WE_j-(2+i+j)H_{ij},\\
\int_\Delta s^i z^j\partial_s K
 &=WE_j-C_{i+j}-iH_{i-1,j}.
\end{aligned}
$$

In the second line the lower endpoint at fixed $z$ is $s=z$.
Therefore

$$
\mathcal D H_{ij}
+\big[(\mu+B\eta)t+(2+i+j)g\big]H_{ij}
=(g+\eta)WE_j-\eta C_{i+j}-i\eta H_{i-1,j}.
$$

Terms multiplied by $i=0$ are omitted throughout. The index pairs
$(0,0),(1,0),(2,0),(0,2)$ close this system. There is no truncation of a
moment hierarchy. Normalizing $E_j$ by $W$ keeps the diagonal coefficient
of its equation positive even at large $t$.

## Network equations and readout

Order the nine fields as

$$
M=(E_0,E_2,C_0,C_1,C_2,H_{00},H_{10},H_{20},H_{02})^\top.
$$

Write the equations above as $qM'+B_0 M=b_0$, with prime denoting
$\partial_u$. Stack the two triples $f_1,f_2$ into a column $f$.
Let $J_f(u)$ be the six-by-nine matrix with $f=J_f M$ defined by
the channel weights above. The six remaining equations are $U'=J_f M$.
There is no constraint on additive constants of $U$.

`dynamics.py` uses a network input $x\in[-1,1]$ with

$$
v=\frac{(1+T)^{1/4}-1}{2},\qquad y=1+v(1+x),\qquad
u=4\log y,\qquad \partial_u=\frac{y}{4v}\partial_x .
$$

Let $V_\theta(x)$ denote the 15 outputs of the same network and $S$ the
diagonal matrix of positive constants in `SCALE`. The physical outputs
are $(\widehat M,\widehat U)=S V_\theta$. The equations for these
outputs have the form $R_0 S V_\theta+D S\partial_x V_\theta+F_0=0$.
The diagonal of $D$ is $qy/(4v)$ for the first nine rows and $y/(4v)$
for the last six. Multiplication by $S^{-1}$ gives the implemented
arrays $R=S^{-1}R_0S$, $D$ and $F=S^{-1}F_0$. The loss uses the
joint pointwise residual. No intermediate field is supplied as a label
to a separately trained integrator.

On the reduced domain, the Maître identity holds for every continuously
differentiable network, regardless of training quality,

$$
\mathcal L V_\theta=\partial_u\widehat U,\qquad
\int_0^L \mathcal L V_\theta\,du
=\widehat U(L)-\widehat U(0)=\mathcal R V_\theta.
$$

The implementation subtracts network outputs at $x=1$ and $x=-1$,
undoes their scales and duplicates the symmetric entries. This identity
concerns the one-dimensional functions $f_m$. No pointwise approximation
of the original three-dimensional density follows from it.

## Uniqueness and residual stability

The implicit description of $f$ is well posed among bounded fields.
The matrix $B_0$ is lower triangular, with diagonal $d_i\ge n_i/2$
where $n_i$ equals $j+1$ for $E_j$, $i+1$ for $C_i$, and $2+i+j$
for $H_{ij}$. This uses $g\ge1/2$ and the signs of the physical
coefficients. The exact fields exist by their defining integrals.

In physical units let

$$
r=q\widehat M'+B_0\widehat M-b_0,\qquad
p=\widehat U'-J_f\widehat M,\qquad e=\widehat M-M.
$$

For $0<a\le t$ the scalar propagation factor in row $i$ satisfies

$$
G_i(t,a)=\exp\!\left[-\int_a^t d_i(v)\frac{dv}{v}\right]
\le (a/t)^{n_i/2}.
$$

The contribution $G_i(t,a)e_i(a)$ vanishes as $a\downarrow0$ for
bounded outputs. Variation of constants yields

$$
e_i(t)=\int_0^t G_i(t,a)
\left[r_i(a)-\sum_{k<i}(B_0)_{ik}(a)e_k(a)\right]\frac{da}{a}.
$$

Thus, row by row, $\|e_i\|_\infty\le b_i^*$ with

$$
b_i^*=\frac{2}{n_i}\left(
\|r_i\|_\infty+\sum_{k<i}\|(B_0)_{ik}\|_\infty b_k^*
\right).
$$

Zero residual forces every bounded solution to agree with the exact
moments, without prescribing any moment values at $u=0$. For each
distinct integral $I_\ell$ the endpoint error satisfies

$$
|(\mathcal R V_\theta)_\ell-I_\ell|
\le L\left(\|p_\ell\|_\infty+
\sum_i\|(J_f)_{\ell i}\|_\infty b_i^*\right).
$$

This is an analytical stability statement. The propagation integrals
are used only in the proof. A maximum on a finite sample cannot certify
the suprema in the bound.

## Scope of the NN claim

The reduction exploits the structure of this family of physical kernels.
It supplies equations and pointwise coefficients. Removing the network
leaves the coupled equations unsolved and the endpoint values unknown.
A conventional differential equation solver could solve the reduced
problem independently. No such solver is required by the readout.

The identity alone establishes only the mathematical readout. Assessing
functional autonomy also requires inspecting the actual network and
optimizer for equivalence to a fixed approximation scheme, examining
what survives direct fitting without the network, and comparing training
against paired controls. Accuracy requires independent references after
predictions have been fixed. These are separate experimental questions.
