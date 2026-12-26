# Four learned readouts for finite-cutoff meson integrals

Run in this directory with the project environment active, in order.

```sh
python train.py
python ridge.py
python readout.py
python verify.py
python score.py
```

The first two commands train, the third evaluates saved product networks, the fourth checks their parameters and arithmetic, and only the last accesses reference integrals. Use Python 3.13, PyTorch 2.9.1 CPU, SciPy 1.16.3, NumPy and mpmath. The scoring script requires the archived precision-water-volume reference CSV in the results tree. All outputs use the mirror. JSON stores model parameters, losses and predictions. The CSV gives relative digits by seed. The Markdown summary includes the paired statistics.

## Three exploratory networks

Each shares 32 hidden units across eight outputs on the Korobov cube of physics.integrand_transformed. Coordinates are independent uniform random draws raised to 1.5. For each channel the scale is the largest absolute target among 1024 samples. Minimize the mean squared asinh of the residual divided by that scale, with 120 full-batch L-BFGS updates (step 0.8, history 20). Inputs are unweighted training examples. No sample average of the target is used as an integral.

* **flux** fits divergence. Each component i uses fields x_i(1−x_i) sin(w·x+b) with learned coefficients per component and channel, plus a learned multiple of x_i². Only the latter coefficients contribute to the net outward flux, so sum them over i.
* **flow** fits a signed mixture of products of three conditional logistic densities. Slopes are softplus of random trainable parameters plus 0.05. Shifts are trainable affine functions of preceding coordinates. Divide each density by the difference of its CDF at 1 and 0 (numerical floor 1e−15). Successive conditional integrals equal one when the floor is inactive. Sum the output weights.
* **wave** fits cos(w·x+b). Multiply each output weight by cos(b+Σw_i/2) times the product of sin(w_i/2)/(w_i/2), with continuous limits, then sum.

All weights and biases are randomly initialized and trained in the full runs. See train.py for Gaussian scales and derivative checks. Frozen runs restart from the same initial state and update only the output matrices. None showed a reliable paired benefit at this budget. These are exploratory results, not an accuracy ranking across equal costs.

## Exchange-symmetric product network (ridge)

Use physical simplex coordinates x,y and u=log(1+t)/L with L=log(1+T). Write s=x+y and d=x−y. For channels (a,b,m,m+1) the transformed function is

    L x^a y^b (1−exp(−Lu))^m exp(g(s,d,u)).

The known powers and Jacobian are shared external factors. Learn the logarithm of the remaining positive factor from pointwise calls to physics.D_R2. No physical coefficient is passed to the network or readout. For two neurons use

    g = Σ P_i(s,d) expm1(r_i u)
    P_i = 10 k_i [(w_i s+b_i)² − (v_i d)² + h_i] / sqrt(1+exp(2r_i)).

Each hidden unit multiplies two reflected affine responses and gates the result plus an offset with a learned exponential. The output k is linear before the final exponential. Exchange symmetry, anchoring at u=0, the quadratic form and two branches are strong priors. The architecture can represent this specific log target exactly. It is also interpretable as nonlinear parametric identification. It is not evidence of high accuracy for arbitrary integrands.

For each seed use 64 independent random triples, mapping the second coordinate to y=(1−x)v, and 256 separate validation triples. Minimize half the mean square log residual divided by 100. Initialize k,w,v uniformly in [0.3,1.5], b in [−0.2,0.2], h in [−1,0.2], rates with independent uniform magnitudes in [1,7] and opposite initial signs. No sign constraint applies during training. Use analytic gradients and inverse BFGS in float64, then continue at 65 decimal digits. For displacement p and gradient change y, update H to V H Vᵀ + ppᵀ/(p·y), V=I−pyᵀ/(p·y), for positive curvature. The refinement uses Armijo backtracking and up to 90 updates.

Each random start trains both arms on identical data, with only k trainable in the control. Keep the first pair with full training loss below 1e−26 or the last of 24 attempts. Both arms continue from that start's fitted parameters. The selection favors convergence of the full model. The estimand is the paired difference under this restart protocol, not single-start performance. Failed attempts' terminal losses and the selected histories are stored. Validation and references are excluded from selection.

## Analytic readout

Write P,Q for the two trained spatial polynomials and r,h for their rates. Expand the output exponential in terms indexed by j,k with denominator j! k!. This series evaluates the trained activation after learning. No series coefficient is fitted by projection. A uniform bound M on |P expm1(ru)|+|Q expm1(hu)| follows from the spatial endpoints d=0, |d|=s and quadratic extrema in s. The absolute exponential tail after degree N is at most exp(M) M^(N+1)/(N+1)!. Multiply by L/2 for a channel integral bound in exact arithmetic. Evaluate through N=92 and compare with 84.

The time factor is the binomial expansion of L(1−exp(−Lu))^m expm1(ru)^j expm1(hu)^k. Each exponential of rate z contributes expm1(z)/z, or 1 for zero. The table differences implement the binomial identity on these analytic values, with no sampled function values.

For spatial moments let P=A s²+B s+C+H d² and Q have linear and constant terms E,F. For W=1 or xy of homogeneous degree q, define M_l(j,k) as the simplex integral of W s^l P^j Q^k. Applying the divergence theorem to the radial field times this integrand gives

    (2+q+l+2j+2k) M_l(j,k) = edge(W P^j Q^k)
       + j [B M_(l+1)(j−1,k)+2C M_l(j−1,k)]
       + k [E M_(l+1)(j,k−1)+2F M_l(j,k−1)].

On s=1, x=(1+d)/2. Even edge moments reduce to integrals on [0,1] of d^a (U+H d²)^j (V+G d²)^k for a=0,2. Integrating the derivative of d^(a+1) times the polynomial product gives the boundary recurrence in readout.py. Symmetry gives the x and y moments as M_1/2 for W=1. Thus only six distinct values are expected among eight channels.

The readout consumes only network parameters and domain metadata. No quadrature nodes, integrand calls, fitted residual corrections or reference values enter it. verify.py repeats the evaluation at 145 versus 110 decimal digits, checks all parameter masks, and tests frozen output stationarity. The scoring references use separate physical-coordinate quadrature at orders 48 and 60. Precision statements apply to the binary physical constants in physics.py and the specified finite cutoffs.

## Post-experiment structural control

Run `python structure_audit.py` after scoring. This separate diagnostic encodes the physical constants directly and must be excluded from neural results. In fact the two target polynomials are −D and R² and the two rates are ±log(1+T). For either polynomial A s²+B s+C+H d², take w=√A, v=√(−H), b=B/(2w), h=C−b², and k=√(1+exp(2r))/10. The existing readout then reproduces the archived references to the 40-digit reporting ceiling without training. See structure-audit.json for the comparison with fitted coefficients.

The large full-versus-frozen gap establishes sensitivity to freezing random features. It cannot establish discovery of the functional form. Treat ridge as specialized parameter identification. The readout imposes equal x and y moments for every model, which already excludes asymmetric perturbations of the shared kernel.
