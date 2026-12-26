# Residual chains with multiplicative hidden layers

Run from this folder in the project environment. The saved runs used NumPy 2.3.0 with Apple Accelerate and one BLAS thread.

```sh
export VECLIB_MAXIMUM_THREADS=1
python checks.py
python run.py full
python run.py frozen
python run.py features
python holdout.py
python smooth.py full
python smooth.py frozen
python smooth.py features
python audit.py
python superposition.py
python score.py
```

Only the last command reads reference integrals. It checks completeness and the hashes of random parameters and training axes within each triplet. The historical reference at T=80 was already public to the experimenter. The new T=71 reference is evaluated separately in physical coordinates after predictions are saved. The asymmetric rational challenge has an analytic integral. These single-seed transfer checks do not constitute a multi-seed transfer study.

## Data boundary

The training callback returns all eight complete functions, including Jacobians. For the physical simplex use x=sv, y=s(1−v), t=exp(Lu)−1, L=log(1+T). The Jacobian is s L (1+t). The chain receives only unit-cube coordinates and pointwise values. It never receives masses, L, channel powers, a log target or a shared physical factor. The channels have independent outputs. The same chain can consume eight unrelated functions, as in holdout.py.

The axes are independently jittered in angle before cosine mapping to the interval, concentrating points near boundaries. A Cartesian product allows efficient batched matrix operations. There are no integration weights. The separate validation triples use uniform random coordinates. The schedule was developed from pointwise training and validation errors. The reported seeds differ from pilot seeds.

## Network and readout

For each block let X, Y, Z be vectors of scalar activations cos(a u+b) or exp(−(a u+b)²) along their respective axes. Each frequency, slope, shift and entry of A,B,C is independently randomized or derived from random draws as in chain.py. A block predicts channel c by

    scale_c Σ_ij (X A)_i (Σ_k Y_k B_kij) (Σ_l Z_l C_ljc).

A and B are internal weights. C is the output layer on products of the two-stage hidden response and Z. The two internal dimensions limit the ranks. Multiplication out would produce a constrained array of separable coefficients, with factors optimized by backpropagation. No decomposition of the label array sets the weights. The chain is also a functional tensor train, a useful alternative interpretation when auditing the source of accuracy.

Replace each activation vector with its integrated values and evaluate the same contractions. For cosine, use cos(b+a/2) sinc(a/2) with sinc(z)=sin(z)/z. For Gaussian, use √π [erf(a+b)−erf(b)]/(2a). Sum the blocks. There is no integration of the remaining error. checks.py compares this implementation with explicit small sums, tests the original physical integrand under the change of variables and checks update masks.

## Optimization and controls

Each new block trains against the current pointwise error divided by its per-channel maximum absolute value. This data-dependent normalization is recomputed independently in each arm. The random initial weights and points match exactly. Later residual targets and normalization factors depend on earlier predictions. Each block uses 165 simultaneous gradient steps. At each step hold τ = mean absolute normalized error + 1e−20 constant and differentiate the loss whose scalar derivative is e/(1+|e|/τ)^0.12. The activation parameters use decaying adaptive moment updates. For weight tensors, multiply the gradient along each mode by a damped Gram matrix power (G+λI)^−0.96 of the corresponding input or adjacent response, cap the relative step at 25%, and use step size at most 0.17. See chain.py for the damping and refresh schedule. Finally revisit every block by backpropagating the combined squared error on a fresh random batch and backtracking.

Full training updates every group. Frozen trains C only from the start. Features holds all scalar activation parameters fixed and trains A, B, C. The cosine network uses six blocks with increasing random frequency ranges. Gaussian uses two blocks as a screening run after poorer pilot convergence. Compare paired controls within each variant only. JSON records the losses, validation diagnostics, starting hashes and estimates. Reconstruction requires rerunning training.

## Limitations relevant to attribution

The fractional Gram power is close to an inverse. With other factors fixed, quadratic loss, unit step, no damping or clipping, and inverse power one, a block update could reduce to fitting a linear least-squares subproblem. The actual optimizer uses simultaneous, damped and clipped gradient steps and a changing robust scale. No orthogonalized activations enter the forward pass. Nevertheless the optimizer can greatly accelerate coefficient fitting even with unchanged random activations. A large gap against C-only training does not by itself establish that learning the frequencies is important. Examine the second control and the pointwise generalization errors before attributing precision to nonlinear feature learning.

## Follow-up with a coordinate map

The second schedule was defined after viewing the initial scores. It uses four new seeds on T=80 and an additional blind cutoff T=67. The two cutoffs reuse the same initializations. Report them separately. smooth.py resumes existing per-run files. Use a fresh checkout without those output files to recompute every run.

The coordinate change x=(1−cos(πu))/2 is applied independently on each axis, for any callback. The model learns f(x(u)). The readout includes the Jacobian π sin(πu)/2 exactly via product-to-sum. For any neuron cos(a u+b) write J(w)=sin(b+w/2) sinc(w/2). The integrated response is π[J(a+π)−J(a−π)]/4. The checks include zero frequency and both resonant limits. The six blocks have a wider range of random frequencies, 144 steps per block, and a final joint batch of 120³ randomly stratified coordinates. Results cannot isolate the effect of the coordinate change alone.

### Structural tests

The finite cosine network restricted to a line is a finite sum of sinusoids. For fixed interior s,v the original time dependence, continued along the real axis, contains an exponential of an exponential and a power of 1−exp(−Lu). For example choose s small and positive so D>0. The resulting curve is nonzero and decays to zero as u grows. A finite trigonometric sum with that limit must vanish identically. Equality on a nonempty real interval would imply equality everywhere by analyticity. In the second schedule the physical curve is composed with a cosine and becomes even and 2-periodic in the new coordinate. An exactly matching finite sum would then be a finite cosine polynomial in πu, hence a polynomial in the original coordinate. The original curve cannot be such a polynomial by the same limit argument. The Gaussian block also has a different continuation since it decays at both real infinities. Choose s small and v close to zero so R²<0 to make the physical continuation grow at negative infinity.

The operator probe in audit.py fits the first block on two callbacks and their sum, always from identical initial weights. It measures nonadditivity on held-out points and checks the optimizer factor P=Φ(ΦᵀΦ+λI)^−0.96 Φᵀ against a scalar multiple of a projector by minimizing ||P²−cP||_F / ||P²||_F. This probes a single optimizer factor at the final damping, not the complete learning map. superposition.py tests additivity of the final estimates after all six blocks on one seed. Exact additivity is expected of the true integral and any fixed linear quadrature rule. Observed nonadditivity can reflect fitting error. Neither test excludes approximate projection by itself.
