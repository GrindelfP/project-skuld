# Independent error certificate

Run `python certify.py` after sealing `predictions.json`. Use Python with assertions
enabled, without `-O` or `-OO`. The script checks the eight stored predictions
of every `full` run at its finite cutoff $T\in\{76.5,80\}$. It records the input
SHA-256, reference intervals and upper bounds on relative errors in
`enclosures.json`. The bounds apply to the saved numbers. They give no guarantee
for future training runs or the infinite integration domain.

## Reference integral

Take $\mu,P,p,c$ to be the exact binary values of `M1**2`, `PP`, `P1P1` and
`PP - P1P1 - P2P2` from the Python expressions. In particular $c$ includes
the rounding of both subtractions. For $x,v\in[0,1]$ put $y=(1-x)v$, $s=x+y$,
$q=t/(1+t)$ and

$$
D=\mu+Pxy+p s(1-s),\qquad R=p(x^2+y^2)-cxy,\qquad H=-tD-qR.
$$

The integrand in $dx\,dv\,dt$ is
$(1-x)x^a y^b q^m e^H/(1+t)$ for $a,b\in\{0,1\}$ and $m\in\{1,2\}$.
The checker integrates this expression independently of the differential system.

## Quadrature error in exact arithmetic

Each coordinate uses 48-point Gauss–Legendre quadrature, exact through degree
95. The time panels have endpoints $0,1,4,16,40,T$. A positive rule exact on
constants incurs error at most twice the domain volume times the uniform error
of any polynomial it integrates exactly. First replace the spatial integral
by its product rule at real $t$, then replace the time integral at each spatial
node. Each error therefore has a volume factor at most $2T\le160$.

**Space.** From $xy\le s^2/4$, $x^2+y^2=s^2-2xy$ and $0\le s\le1$,

$$
-.03251\le D\le .090001,\qquad -.01961\le R\le .10291.
$$

Thus $-7.31\le H\le2.63$ and $|H+2.34|\le5$. The degree-46 Taylor polynomial
of the exponential about $-2.34$ gives a polynomial of degree at most
$2\cdot46+3=95$ in each spatial coordinate after multiplication by the
prefactor. The prefactor is bounded by one. The spatial error is at most
$160 e^{2.63}5^{47}/47!<6.2\cdot10^{-24}$.

**Time.** Map the Bernstein ellipse of parameter $\rho=2.5$ affinely to each
panel. Its real semiaxis before mapping is $(\rho+\rho^{-1})/2=1.45$.
Throughout the mapped ellipses $\Re t\ge-.225$ and $|t|\le90$, so the pole
at $-1$ lies outside and $|q|\le1+1/.775<2.3$. The integrand is analytic there
and bounded by $2.3^2\exp(90\cdot.090001+2.3\cdot.10291)/.775<40000$.
The Chebyshev coefficients of order $k>0$ are bounded by
$2\cdot40000\,\rho^{-k}$ by the Cauchy estimate under the substitution
$z=(w+w^{-1})/2$. Summing from $k=96$ gives a total time error below
$160\cdot2\cdot40000\,\rho^{-95}/(\rho-1)<1.4\cdot10^{-31}$.
The checker expands each interval by at least $10^{-22}$ on both sides to
cover both errors.

## Enclosing the finite sum

Integer endpoints represent multiples of $1/S$ with $S=2^{224}$. Addition and
subtraction are exact on this grid. Product extrema use all four corners.
Products, positive divisions and positive reciprocals round lower endpoints
down and upper endpoints up. Input conversion checks exact representability.

The mpmath nodes supply guesses only. Exact rational evaluations of $P_{48}$
verify opposite signs at the ends of 48 disjoint brackets in $(-1,1)$.
These brackets contain all roots. At a root $\xi$, the weight after mapping
to $[0,1]$ equals
$(1-\xi^2)/(48^2 P_{47}(\xi)^2)$ by the Legendre derivative identity.
Interval recurrence encloses $P_{47}$, and the checker verifies positivity
of every weight.

For an exponent endpoint $h$, the checker verifies $u=|h|/32\le1/4$.
Downward Horner evaluation through degree 24 loses less than
$\sum_{j\ge0}4^{-j}<2$ grid units since each stage multiplies by $u/k$.
The Taylor remainder is bounded by $2/(4^{25}25!)$. Adding both allowances
to the upper endpoint, squaring outward five times and taking a reciprocal
for negative $h$ encloses $e^h$. Monotonicity then encloses the exponential
of the full interval.

## Relative error and decimal parameters

For a reference enclosure $[A,B]$ the checker requires $0<A\le B$ and
$B-A<10^{-21}$. For the saved prediction $v_*$ it computes
$\epsilon=\max(|v_*-A|,|v_*-B|)/A$ in rational arithmetic.

For exact decimal $(\mu,P,p,c)=(.09,-.49,-.0196,-.4508)$ let $\Delta$
denote each binary coefficient minus its decimal counterpart. Using
$xy,s(1-s)\le1/4$ and $x^2+y^2\le1$, `decimal_shift()` bounds the change
in $H$ by the exact rational

$$
\eta=80\left(|\Delta\mu|+\frac{|\Delta P|+|\Delta p|}{4}\right)
+|\Delta p|+\frac{|\Delta c|}{4}<1.634\cdot10^{-15}.
$$

Positivity bounds the ratio of the two integrals between $e^{-\eta}$ and
$e^\eta$. The triangle inequality and $e^\eta\le1/(1-\eta)$ give the
relative error bound $(1+\epsilon)/(1-\eta)-1$ for the same prediction
against the decimal integral. Both bounds round upward in units of $10^{-24}$.
