# A direct operator for a two-parameter family of finite-cutoff integrals

This research experiment fits a single map from the parameters of a known
integrand graph to the values of eight integrals. Each seed is an independent
replication of that model. Inference uses one replication, with no ensemble,
selection by test score, evaluation of the integrand or optimization.

From this directory, with NumPy and the saved weights, a new point can be
evaluated with

```sh
python predict.py 0.311 0.531
```

The default seed is the first prescribed seed. The second argument is positive
$Q=-PP$, **not** its square root. To reproduce the original inputs use
`python predict.py 0.3 0.48999999999999994`. Values printed by a fresh run
can depend on matrix multiplication order in the last few places.

## What is learned

Let $s=\alpha_1+\alpha_2$, $z=t/(1+t)$ and $p=0.14^2$. Within the fixed
physical graph, the three internal masses equal $M>0$, the two external
virtualities equal $-p$ and $PP=-Q$. The channels have $a,b\in\{0,1\}$,
$m\in\{1,2\}$ and $n=m+1$. Their integrals are

$$
I_{abm}(M,Q)=\int_0^{80}\!\int_{\alpha_i\ge0,\ s\le1}
 \alpha_1^a\alpha_2^b z^m
 \exp\big[t(-M^2 + Qz\alpha_1\alpha_2 + p(s-zs^2))\big]
 \,d\alpha_1\,d\alpha_2\,\frac{dt}{1+t}.
$$

Expanding the exponent recovers the original $-tD-zR^2$. Exchanging the
two spatial coordinates proves $I_{01m}=I_{10m}$. A change of mass or
invariant changes the integrand, even for the same discrete channel.
The representation is a complete description only on this restricted family.
The units, domain, split and pre-score decisions are in [protocol.md](protocol.md).

Use $x=((M-.30)/.03,(Q-.49)/.095)$, and let $[v,1]$ append a bias input.
For branch $k$ the row-vector forward equations are

$$
h_k=\sin([x,1]A_k),\qquad
g_k=\phi_k([h_k,1]B_k),\qquad
F_k=[g_k,1]C_k,\qquad
F=F_1+6\cdot10^{-6}F_2.
$$

The widths and activations are $(5,12,\sinh)$ and $(7,31,\sin)$.
There are $165+461=626$ scalar parameters, including biases.
The two linear heads implement a single affine readout on the concatenated
second-layer features, with redundant output biases. Multiply the six outputs
by $(1,.3,.1,1,.3,.1)$ and repeat entries 2 and 5 in one-based indexing.
Those scales are fixed unit choices. The scalar branch gains can be absorbed
into the heads. No series, moment table or fitted integrand is decoded.

Each matrix, including the bias row, is independently sampled from a normal
distribution of standard deviation gain divided by the square root of fan-in
excluding the bias. The three gains in each branch are $(.24,1,1)$ and
$(.24,1,.003)$. The small second readout initializes a correction on the scale
of residuals seen on development examples. All hidden neurons have nontrivial
random starts and are trained in the primary model. The exact head refit
and the column-normalized linear controls remove the advantage from small
initial readout scales. The broader controls use first-layer gains .32 and .66.

## Training and removal

The 1024 training labels and 256 validation labels per distinct channel use a
40-point Gauss–Legendre rule on each axis in $\alpha_1$, $\alpha_2/(1-\alpha_1)$
and $\log(1+t)$. Only those splits can be passed to labels.py. The saved
labels were also checked against order 56 and independently enclosed by
[integer interval calculations](certification.md). Validation informed the
architecture and the regression controls. No validation or test labels are
used in the gradient updates.

Let $y$ be the training labels in output units. First train the branches in
order on the first 512 training functions, minimizing squared residuals
against $y$ then $(y-F_1)/(6\cdot10^{-6})$ with caps of 155 and 160 iterations.
Next jointly refine on all 1024 functions for at most 220 iterations.
For residual $r=y-F$, define $e_i=|r_i/y_i|$. In refinement the diagonal
weights are $W_{ii}=(1+(e_i/(2\bar e))^2)^{1/4}/y_i$. Hold them fixed during
each trial, minimizing $\|Wr\|_2^2$. Warm starts use identity weights.
Write $J=W(\partial F/\partial\theta)D$ for the selected columns,
where $D$ scales the columns to unit norm in refinement and is the identity
during warm starts. With $H=J^TJ+\lambda I$, the initial damped step is
$d_0=H^{-1}J^TWr$. Trial corrections iterate

$$
d_{j+1}=d_0+H^{-1}J^T\big(W[r(\theta+Dd_j)-r(\theta)]+Jd_j\big).
$$

The implementation solves via Cholesky and accepts only strict loss decreases,
increasing damping after failed trials and decreasing it after successes.
See fit.py and optimize.py for trial limits and thresholds. This is nonlinear
training on other functions. The Jacobian and the damping loop disappear at
inference. Learning histories store iteration, initial residual magnitude
(RMS for warm starts, weighted norm in refinement), damping, zero-based
trial and correction indices, acceptance and linearization defect divided by
the initial residual norm. Failure to find a decreasing step ends that stage.

Every paired run starts at the same matrices. The following controls share
data and use the same step caps and stopping conditions as the full model.

- `frozen` updates only the two output matrices, including biases.
- `fixed_first` fixes both first layers and learns the rest.
- `flat_first` or `flat_second` removes the nonlinearities at that depth,
  training all remaining matrices. With identity second activations each
  branch collapses to a direct affine mixture of first-layer sines.

Separate least-squares controls use the same train/validation splits.
Their candidate weights and singular cutoffs are given in controls.py.
Selection maximizes the minimum validation digits. Only development metrics
floor relative error at machine epsilon. Final scores use the interval data.

- `head_ls` refits both final hidden banks and a constant directly.
  `dictionary` includes all initial hidden activations from both depths,
  both coordinates and a constant, freeing every mixture at once.
- `tangent` fits $F_0+J_0\delta$ for the entire initial parameter Jacobian,
  retaining shared parameter directions. These controls need no trained weights.
- `paths` also frees products of first- and second-layer activation derivatives
  along all paths, even those coupled in $J_0$. This gives 1245 columns
  **per channel**, with separate fitted coefficients, before numerical rank
  selection. The prefix `broad_` uses the broader initial gains.
  As a supplementary check added after validation and before test scoring,
  `rank_control.py` also compares both path dictionaries with ranks 64 through
  104 selected on validation. This limits the effective number of fitted
  coefficients to 624. The dictionary, SVD cost and conditioning still differ.
- `poly_d` directly fits bivariate Chebyshev polynomials of total degree $d$
  to the training answers, with $3(d+1)(d+2)$ free coefficients in total.
  These approximate the parameter-to-answer map by a different mechanism.

## Reproduction

Run from this directory in a fresh results mirror with the project environment
activated. Training uses NumPy and SciPy. Verification adds PyTorch and mpmath.
The script refuses to replace sealed predictions. The digest is the last line
from the seal command. Use the digest for the run being checked.

```sh
export VECLIB_MAXIMUM_THREADS=1
python experiment.py prepare
python check_labels.py
python experiment.py neural --workers 3
python experiment.py controls --workers 1
python rank_control.py
digest=$(python experiment.py seal)
python verify.py --sha256 "$digest"
python score.py --sha256 "$digest"
```

A saved run can be checked with verify.py alone using the recorded digest.
The independent forward replay uses 55 decimal digits. The scoring directory
stores the original eight, three blind subsets, the blind union, per-integral
digits and worst-case relative error bounds. All repeated channels remain in
the raw records. Use `unique6` for the paired analysis. The interval guarantee
applies only to recorded outputs at evaluated input points.

The sealed predictions have SHA-256
`5f47b4d79b6b1265ddc3894a88bbde1d6876ee625eada9fe7a4530a8111a57b1`.
The score directory holds summary.json, references.json, digits.csv and
the full precision per-output records in scores.json.gz. On the eight
original channels the minimum, mean and maximum relative digits across six
initializations were 10.866, 11.352 and 13.190. On the 132 new input pairs
they were 10.410, 11.553 and 14.871. These refer to all eight channels,
counting the two symmetry duplicates. A degree-14 polynomial in the two
parameters and the expanded broad-initialization derivative regression
both achieved higher minimum accuracy. No superiority over those
alternative approaches follows from this experiment.

After scoring, we used the **same weights** for a stress check on a new sample.
Of 150000 candidates, 20000 lie on edges. Select 64 points by decreasing
maximum channelwise range across seeds divided by the mean prediction,
enforcing separation of at least .115 in normalized maximum norm.
Also generate 64 fresh uniform pairs. The criterion picks possible difficult
cases, without using their answers. It can miss a common error of all models.
To reproduce this follow-up in a fresh run, use

```sh
challenge_digest=$(python challenge.py)
python challenge.py --sha256 "$challenge_digest"
```

The recorded supplemental digest is
`6bbbd7993d90cf2b5f4c453bbd85f1a95b5354edee42e6e2e0ce60777e41e46f`.
The two minimum digits were 10.415 (disagreement) and 10.597 (uniform).
This sample was added after the main evaluation and is reported separately.
