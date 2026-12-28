# Neural primitives for the finite-cutoff meson integrals

The method solves for six distinct primitives and nine auxiliary fields in one network. It uses the equal masses, equal external virtualities and channel powers of `physics.py`. The input is a coordinate along the integration interval. The training targets are local differential constraints derived from the physical expression. Evaluating the trained model at two endpoints gives all eight estimates.

[Derivation and stability](derivation.md) · [Experimental design](protocol.md) · [Independent error certificate](certification.md)

## Running the experiment

Run from this directory with the project Python environment active. To train just one network with the first seed, run

```sh
python solve.py --cutoff 80 --seed 1021
```

This path needs no stored files, classical controls or scoring data. In Python, call `solve.integrate(cutoff=80., seed=1021)`. Each call trains from scratch. The two tested cutoffs are 80 and 76.5. The code uses NumPy 2.3.0, SciPy 1.16.3, PyTorch 2.9.1, mpmath 1.3.0 and Python 3.13.18 on an Apple Silicon CPU. Differences in linear algebra and elementary functions can affect the final digits.

For a new complete run, execute the commands below in order. These commands replace the corresponding files in the results mirror. To check an existing run, skip `run.py` and keep the original forecasts. Run Python with assertions enabled.

```sh
python checks.py
python run.py --workers 3
python score.py
python certify.py
python verify.py
python probe.py
python mix_control.py
```

* `checks.py` compares local divergence identities, derivatives and update masks to an independent PyTorch implementation. It uses synthetic weights.
* `run.py` records the predictions, parameter arrays, training histories and checksums. Each job reinitializes its RNG. The only calls to direct least squares are inside the separate classical control jobs.
* `score.py` computes relative digits, paired statistics and two independent refined references. `certify.py` additionally encloses the original integrals using integer interval arithmetic and a truncation bound. All reference work runs **after** prediction.
* `verify.py` checks the archived starting states, batch hashes, update masks, outputs, reference intervals and prediction hashes. It reevaluates the full network endpoints with 65 decimal digits and measures the effect of bypassing the second sine without refitting.
* `probe.py` and `mix_control.py` are retrospective diagnostics. Their predictions never enter the primary comparison.

## Neural field

For each real input $x\in[-1,1]$ the network computes

$$
h_i(x)=e^{c_i x-|c_i|}\sin(w_i x+b_i),\quad
z_j(x)=\beta_j+\sum_i V_{ij}h_i(x),\quad
Y_k(x)=\sum_j C_{jk}\sin z_j(x).
$$

The first layer has 434 units, the second 15, and the output 15. There are 8,052 trainable scalars. The envelope stays bounded by one. Its derivative in $c_i$ uses $\operatorname{sign}(0)=0$ at the kink. The 15 physical outputs equal `SCALE` times $Y$. The last six are primitives. The constants in `SCALE` are fixed magnitudes to balance residual components. The network receives no moment or integral values.

The first layer is split into four groups for initialization and block optimization. For a group with width $n$, draw $w$ uniformly on $[-F,F]$, $b$ uniformly on $[-\pi,\pi]$, and $c$ as the product of independent uniforms on $[-0.88F,0.88F]$ and $[0.1,1]$. Each entry of its incoming contribution to the second layer is Gaussian of standard deviation $a/\sqrt n$.

| Width | F | a | Step divisor | Updates |
|---:|---:|---:|---:|---:|
| 64 | 16 | 0.16 | 1 | 14 |
| 98 | 33 | 1e-10 | 1e-2 | 12 |
| 124 | 49 | 1e-14 | 1e-4 | 12 |
| 148 | 68 | 1e-17 | 1e-6 | 12 |

The small initial couplings allow later groups to refine a smooth fit. Every group enters the forward pass from the start. The shared bias has Gaussian standard deviation 0.05. Add independent centered Gaussian noise of standard deviation 0.04 to a diagonal matrix with entries drawn independently on $[2.8,3.2]$ to initialize $C$. All Gaussian draws are centered. No frequency grid, physics coefficients or ready-made basis are supplied to the neurons.

## Loss and updates

Each seed generates 598 independent sine transforms of uniform draws on $[-\pi/2,\pi/2]$ and the two endpoints. Each of 50 batches uses both endpoints and 238 other points sampled without replacement from this pool. No batch averages of the target function enter the estimate. At each update, take the 3,600 scalar residuals $r$ from `dynamics.system`. Hold $\delta=3\operatorname{RMS}(r)$ fixed for that update and minimize

$$
\sum_l \left[\sqrt{1+(r_l/\delta)^2}-1\right].
$$

The optimizer visits the groups in table order. Each step jointly updates the current group, its rows of $V$, the shared $\beta$ and $C$. All parameter groups undergo training. This schedule keeps the nonlinear system small. Other groups retain their current values during a step. Let $P$ be a diagonal scaling on the selected parameter columns. The scales for $(w,b,c)$, $V$, $\beta$ and $C$ are respectively the step factor divided by the table divisor, one, one and the step factor. The factor is 0.7 in the first six updates and 0.1 thereafter.

Let $D_{ll}=(1+(r_l/\delta)^2)^{-1/4}$, $J=D(\partial_\theta r)P$ and $H=J^\top J+\lambda I$. A damped Gauss–Newton step starts with $d_0=-H^{-1}J^\top D r$. Evaluate the actual loss at $\theta+Pd$. For a rejected trial with residual $r_*$, optionally correct the linearization by

$$
d\gets d_0+H^{-1}J^\top[D(r-r_*)+Jd].
$$

Use at most four trials per factorization and discard corrections larger than $0.9\|d_0\|$. Cholesky solves are used throughout. Damping starts at 0.003 per group, increases fivefold on failure and drops tenfold on acceptance with a floor of $10^{-10}$. After 15 failed damping trials the step is skipped. Only improving steps are accepted. The objective scale and sampled points can change between updates. Loss values should only be compared within a step. No linear head is solved separately in the neural optimizer.

## Mechanism and controls

The model approximates the implicitly defined reduced integrand by differentiating the last six physical outputs. The entire readout is their endpoint difference plus duplication of symmetric channels. There is no time stepping, quadrature, training-point sum, post-fit expansion or residual integration in this path. The exact reduction leaves an unsolved differential problem.

* `frozen` learns $C$ alone. `head_ls` provides a direct linear fit of $C$ to the entire initial residual design as an external control.
* `features` fixes $(w,b,c)$ and learns $V,\beta,C$. `plain` replaces the second sine by the identity and retrains all layers. The latter can collapse to a single sum of damped sine units.
* `polynomial` fits 15 independent Chebyshev polynomials of degree 64 by pivoted QR on all training points, omitting six arbitrary constants. This is a classical solver of the same reduced equations. Its coefficients and outputs are never passed to the neural solver.
* `fixed_mix` keeps $V$ at initialization and trains the other layers. The initially tiny couplings in the later groups limit this control. Its results characterize this training protocol.
* The superposition probe perturbs the scaled source in the first equation by $\pm10^{-7}\cos(173x)$ at fixed input points and reruns the entire optimization. These are synthetic source arrays outside the physical benchmark.

Dropping the network and fitting the same nested expression directly still entails optimizing the shared hidden units and the sine of their learned mixtures. Replacing that sine by its argument changes the function. In the nonlinear model, even one nonconstant hidden mixture can generate infinitely many terms upon expansion. There is no finite table of fixed spectral coefficients or rule to integrate them in the implementation. The late optimization steps can be nearly linear locally. They still differentiate the current compositions and minimize a robust loss with damping and changing batches. This differs from fitting a fixed global polynomial by a single linear solve. The comparison measures sensitivity within the chosen model. It gives no general advantage over classical methods.

## Reading the results

`predictions.json` holds every primary forecast in the order of `physics.PARAM_SETS`. `digits.csv` records $-\log_{10}(|\widehat I-I|/|I|)$, and `summary.md` groups these by mode, channel and cutoff. A few raw scores exceed 16 because of small floating-point discrepancies. Use the worst case and the interval bounds in `enclosures.json` for accuracy claims. `weights.npz` uses keys of the form `{cutoff:g}_{seed}_{mode}_{array_index}`. The ten arrays alternate first-layer parameters and mixture matrices, followed by the shared bias and output matrix. `training.json` names its history fields. The tangent defect is the norm of the nonlinear residual change minus its linear prediction divided by the norm of that linear prediction, with the current robust weights applied. The end-of-run uniform grid includes the two training endpoints. It is a diagnostic only.
