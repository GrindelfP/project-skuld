# Integrating a learned positive density

Each channel has its own network. The input is three cube coordinates. There
are no channel IDs, shared fits, symmetry constraints or physical constants
in the network. The finite upper limit belongs to the data adapter.

## Reproduction

From this directory in the project environment, with a C++17 compiler, run
the following in order. Training overwrites the corresponding artifacts.
Use normal Python with assertions enabled. To check archived runs execute
only the last two commands. Exact data hashes depend on the numerical stack
(macOS, Python 3.13.18, NumPy 2.3.0, SciPy 1.16.3, mpmath 1.3.0).

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python run.py
python readout.py
python extended.py
python directions.py
python checks.py
python score.py
```

The two C++ kernels assume polynomial shape (5,5,18). Binaries live in
temporary directories. The mirror contains fit and stress-control weights,
histories, prediction hashes, two truncations, a precision check, per-seed
digits and the paired summary. History columns give training log RMS, maximum
absolute log residual and damping at the start of each outer iteration.

## Data and network

Write the cube coordinates as w=(s,v,u), with (X,Y,Z)=2w−1. The physical
simplex coordinates are sv and s(1−v), with Jacobian s. Time is
t=exp(Lu)−1 with L=log(1+T) and Jacobian L(1+t). Only problem.py evaluates
the **whole** transformed density including both Jacobians. Each fit uses its
log at 768 independent random points and validates at 1536 other points.
Each centered coordinate is the sine of a uniform angle on [−π/2,π/2],
with probability 0.045 of resampling its endpoint distance log-uniformly
between 1e−11 and 1e−4. No sample average estimates an integral.

The prediction is

    f̂(w) = exp(P) ∏ w_i^p_i (1−w_i)^q_i
    P = b + Σ_r S_r(X,Y) H_r(Z)
    S_r = Σ_j a_rj ∏_k (A_rjk X + B_rjk Y + C_rjk)
    H_r = h_r,17
    h_r,l = (m_rl Z + n_rl) h_r,l−1 + o_rl

There are four branches, three products per branch, four affine factors
per product. All 371 scalars are trained. Independent normal starts use
standard deviations 0.08 for the intercept and six exponents, 0.55 for
the spatial factors, 1 for gains, 0.2 for initial states and (0.13,0.12,0.25)
for (m,n,o). Means are zero except for m with mean 0.9.

For log residual e, set a=3 RMS(e). Hold a fixed for the local step.
The robust penalty per point is a²[(1+(e/a)²)^0.7−1]/1.4. Its derivative
is We with W=(1+(e/a)²)^−0.3. With the analytic log Jacobian J, form
H=JᵀWJ and solve for a damped gradient step d=0.85(H+Λ)^−1 JᵀWe.
The diagonal Λ_i is (1+H_ii) times the larger of 1e−13 and damping times
max(penalty_i,min(0.05,0.0005 RMS^1.4)). Penalty is 1e−10 for initial
states and injections o, 1 elsewhere. Up to six corrections use the same
factorization and JᵀW times the discrepancy of the proposed log output
from the tangent prediction, with early exits in network.py. Accept a
step only for lower residual norm, exponents above −0.85 and absolute
parameters below 1e7. Damping starts at 0.002, multiplies by 4 on rejection
and 0.38 on acceptance with floor 1e−13. Stop at max residual below 5e−13,
30 unsuccessful trials or the step limit. The linear solve updates the
local search direction. It never assigns global regression coefficients.

## Pairing and selection

Seeds 1201, 1213, 1217, 1223 are split by channel and cutoff. For a given
split all arms start with the same weights and data. The primary arms have
135 steps each. The first start with full validation maximum below 1e−11
and absolute weights below 40 is retained, with a limit of 20 starts.
Rejected starts retain validation maxima. This conditions the comparison
on convergence of the full fit. First-start subset statistics are descriptive.
The extra directions control replays the retained start with 270 steps.

|Arm|Free parameters|What learns|
|---|---:|---|
|full|371|Everything|
|output|19|Intercept, boundary exponents and gains a|
|fixed|91|Output plus initial states and injections o|
|shape|207|Also all affine biases C and n|
|directions|275|Everything except A and B|

## Analytic readout

Only after training, expand P by multiplication in 52 decimal digits.
Change polynomial coordinates using x T_j=(T_{j+1}+T_{|j−1|})/2, without
sampling. Let c be the constant Chebyshev coefficient, Q=P−c. Accumulate
exp(Q) starting at 1 by repeated multiplication by Q/n using the
Chebyshev product identity. Contract each term with three normalized
beta moments of T_j(2w−1). Integration by parts gives

    M_0 = 1, M_1 = (p−q)/(p+q+2)
    M_{j+1} = [2(p−q) M_j + (j−p−q−2) M_{j−1}] / (j+p+q+2).

Multiply the sum by exp(c) ∏ Beta(1+p_i,1+q_i). This evaluates a series
for the trained model. It uses no function grid, residual or fitted
spectral projection. Absolute convergence follows from bounded Q and
integrable endpoint factors.

The product has submultiplicative coefficient 1-norm. With R=||Q||₁
and discarded mass d_n, propagate b_n=R b_{n−1}/n+d_n starting from zero.
Add the accumulated b_n and a geometric tail (||term_n||₁+b_n)R/(n+1−R)
when n+1>R. Divide by the computed scaled sum for relative_truncation.
This estimates truncation in exact arithmetic and excludes roundoff.
The primary threshold is 1e−21, with 1e−16 for sensitivity. A separate
two-limb kernel at 1e−24 checks every full prediction with higher precision
moments and prefactor. It never replaces or adjusts the primary value.

## Scoring

Only score.py accesses reference integrals, after completeness and hash
checks. The historical T=80 benchmark is supplemented by an unopened T=73
test of the same family. The latter uses 62-digit reference arithmetic
at orders 38 and 48 with relative agreement within 1e−28. Constants follow
physics.py. Report −log10 relative error. Require at least ten digits in
each full run and, per cutoff and control, mean paired gain S ≥ 1 with a
positive lower two-sided 95% Student limit over four seed means. The
eight channels within a seed are correlated. Intervals are descriptive
with only three degrees of freedom.

For sensitivity, take max(1e−12, twice the truncation estimate plus the
coarse/fine relative change), add the extended change for full, worsen
full errors by this allowance with a floor of 1e−11 and improve controls
by their allowance. Repeat the gate. This is a stress test, not an
interval arithmetic certificate. No individual last-place digit is claimed.
