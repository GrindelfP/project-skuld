# Neural primitives for the finite-cutoff meson integrals

**Status after the removal audit.** The stored estimates pass the numerical accuracy check. The necessity of the trained neural representation remains unconfirmed. Direct scalar coefficient fits on the same initially sampled functions meet the accuracy target with the same residual and endpoint readout. This limits the attribution of accuracy to the network. It does not establish that the full optimizer runs a separate integration algorithm.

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


## Retrospective removal audit

Run these additional commands after the original archive is available. They write separate files prefixed with `removal` in the same results mirror. The original protocol and scored predictions stay unchanged.

```sh
python removal.py coefficients
python removal.py zero
python removal.py dictionary_ls
python trajectory.py
python score_removal.py
```

The earlier `frozen` control gives each output a choice of 15 fixed mixtures. To test whether 434 untrained first-layer functions alone suffice, set their shapes to the initial values and simultaneously remove the second sine. The expression then becomes

$$
Y=(h_0V+\beta)C=h_0A+d,\qquad A=VC,\qquad d=\beta C.
$$

Every pair of coefficients $A,d$ can be represented by choosing $C=I$. This is an exact statement for the **joint ablation**. The full model contains a sine between the two matrices. The ablation must be fitted afresh. Bypassing that sine on already trained weights answers a different question.

The iterative controls use all 434 functions and a constant, with separate scalar coefficients for each output. They retain the original 600 points, 50 batches, group widths, pseudo-Huber scale rule, damping policy and endpoint differences. The damped steps operate directly on the active coefficient rows and intercept. There are no trainable frequencies, phases, exponential slopes, shared mixing matrix or nonlinear composition. The coefficients are linear parameters of the fields. Robust reweighting and acceptance still depend on the residual. This is a comparison of mechanisms at matched batch counts, with different parameter metrics and computational costs.

* `coefficients` starts from the folded **initial** affine expression. `zero` starts all field coefficients at zero and uses only the sampled shapes.
* `dictionary_ls` is a separate, direct unweighted linear fit. Column-pivoted QR on the centered function values stacked above their derivatives selects numerically independent functions before fitting. The constant is retained separately. The threshold is the leading absolute diagonal times machine epsilon times the larger matrix dimension. A second pivoted least-squares solve uses the full 600-point system with the same dimension-based relative tolerance. The QR and rank decisions apply only to this classical control.

The replay checks every final array against the original archive. At the start of each group write $Y_0=\sin(z_0) C_0$. Use the **observed** increments of $V,\beta,C$ for that group to form

$$
Y_{\rm aff}=Y_0+\sin(z_0)\Delta C+
\left[\cos(z_0)\odot(h_{0,g}\Delta V_g+\Delta\beta)\right]C_0.
$$

This ignores changes in first-layer shapes, higher orders of the sine and products of increments. Each stage restarts at the actual previous state. The relative defect is the Euclidean norm of $r(Y_{\rm aff})-r(Y_1)$ divided by the norm of $r(Y_1)-r(Y_0)$ on the diagnostic grid, where $Y_1$ is the actual end of the group. This diagnostic depends on the trained trajectory and cannot serve as an independent prediction.

The scoring script verifies hashes, the affine identity and the coefficient Jacobian. It writes `removal.md` and `removal_digits.csv`. All new comparisons are retrospective on already scored problems. The claims concern the finite sample of tasks and seeds.
