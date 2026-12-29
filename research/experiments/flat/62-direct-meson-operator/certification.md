# Independent reference intervals

This calculation is for **external scoring after predictions are fixed**.
It bounds the error for the real integral at the binary64 coefficients
$\mu=\mathrm{float}(\mathrm{mass})^2$ (rounded as in Python),
$p=\mathrm{float}(0.14^2)$ and the supplied binary64 $q=-PP$.
In particular, distinguishing $0.70^2$ computed in binary64 from the
literal $0.49$ is the caller's responsibility. The cutoff is exactly 80.
The intervals do not bound errors on untested functions.

## Kernel and Taylor remainders

Put $s=\alpha_1+\alpha_2$, $z=t/(1+t)$ and $u=t/80$. Substituting the
equal masses and equal external virtualities into the physical kernel gives

$$
-tD-zR^2=A+B,\quad
A=qtz\alpha_1\alpha_2-\mu t,\quad
B=pt(s-zs^2).
$$

The remaining weight is $\alpha_1^a\alpha_2^b z^m\,dt/(1+t)$ times
simplex area measure. For $0\le\mu\le 7/40,\ 0\le q\le7/10$, each
nonnegative term in the difference $A$ is at most 14.
Also $0\le B=p(ts(1-s)+zs^2)\le 21p\le 21/50$.
The clipped exponent in the physical implementation thus has no effect.

Use the product of Taylor polynomials in $A$ and $B$ of degrees $J=88$
and $K=27$. Define $a_*=14^{J+1}/(J+1)!$ and
$b_*=(21/50)^{K+1}/(K+1)!$. The individual absolute remainders are
bounded by $e^{14}a_*$ and $e^{21/50}b_*$. Expanding the product
of the two differences from the exact exponentials bounds the integrated
absolute error by

$$
\frac{5}{2}\,3^{15}(a_*+b_*+a_*b_*).
$$

Here $\log 81<5$, the simplex has area $1/2$, and the other weights
are at most one. This is below $2.21\cdot10^{-27}$ per channel.

## Integer evaluation

Use $X_j=(20q)^j/j!$, $Y_l=(-80\mu)^l/l!$ and
$H_{d,r}=\int_0^{80}u^dz^r\,dt/(1+t)$. The product of polynomials
integrates to $\sum_{j+l\le J}X_jY_lC_{jl}$, where

$$
C_{jl}=\sum_{k+n\le K}W_{jkn}H_{j+l+k+n,j+k+m},\qquad
W_{jkn}=\frac{(-1)^k(80p)^{k+n}4^j(j+a)!(j+b)!}
{k!n!(2j+a+b+1)!(2j+a+b+2k+n+2)}.
$$

Indeed $k,n$ count factors of $-ptzs^2,pts$ respectively. At fixed $s$,
put $\alpha_1=sv,\ \alpha_2=s(1-v)$ with Jacobian $s$. The beta integral
over $v$ gives the factorial ratio and the monomial in $s$ gives the
last denominator. Symmetry exchanges channels two and three in each group.

All fixed-point operands have scale $S=2^{192}$. The NumPy object arrays
used in this path hold arbitrary-precision Python integers. Start $H_{0,0}$
from the first $N=98$ terms of $\log81=4\sum_{i\ge0}4^{-i}/(2i+1)$.
The omitted geometric majorant $16/(3\cdot4^N)$ is less than $1/S$.
Allow one unit per floor and one for this tail. The exact recurrences are

$$
H_{0,r}=H_{0,r-1}-(80/81)^r/r,\quad
H_{d,0}=1/d-H_{d-1,0}/80,\quad
H_{d,r}=H_{d,r-1}-H_{d-1,r}/80 .
$$

The first follows by substituting $z$. The other two follow by the
identity $1-z=1/(1+t)$. Propagate absolute integer radii by addition,
rounding radii divided by 80 upward and adding one for each floor.

Let lowercase $h,w,x,y,c$ denote the integer approximations to
$SH,SW,SX,SY,S^2C$. The rational weights and powers are rounded
within one integer unit. If $e_h$ bounds the integer moment error, then

$$
|c-S^2C|\le \sum_{k+n\le K} (5S+|w|e_h)\le e_c
$$

by $H<5$ and the triangle inequality, with $e_c$ computed using the
largest row sum of absolute integer weights. The final integer dot product
has scale $S^4$. Its absolute rounding error in integer units is at most

$$
e_c\sum_{j+l\le J}(|x_j|+1)(|y_l|+1)
+\max|c|\sum_{j+l\le J}(|x_j|+|y_l|+1).
$$

Divide by $S^4$, add the rational Taylor bound and round the lower and
upper endpoints outward at 50 decimal digits. The separate
Gauss–Legendre calculation uses the original $D,R^2$, simplex coordinates
and $\log(1+t)$ in binary64. Its agreement checks the derivation and
implementation empirically. Only the interval calculation supplies bounds.
