# Screening learned activation shapes in multiplicative networks

Research-only screening protocol. No script in this directory certifies compliance. Do not use a diagnostic score as an accepted integration result.

## Reproduction

Use the project environment. From this directory run

```sh
export VECLIB_MAXIMUM_THREADS=1
python checks.py
for mode in full phase fixed frozen; do python screen.py "$mode" 80; done
python gate.py 80
```

Only when the shortlist is nonempty, review the architecture, the small-residual behavior and the optimizer. For candidates surviving that review, the following commands reserve a new cutoff for testing the locked procedure. Do not tune from its scores.

```sh
for mode in full phase fixed frozen; do python screen.py "$mode" 73; done
python gate.py 73
```

Each JSON run contains block initialization and axis hashes, residual normalization scales, loss diagnostics, validation errors and predictions. Reconstruct the weights by rerunning the seeded procedure. The gate requires a complete paired set before accessing references. Historical scores at the standard cutoff are already known, so this stage is exploratory.

## Architecture and loss

The adapter maps a centered cube to the physical domain with s,v,u shifted to [0,1], x=sv, y=s(1−v), t=exp(Lu)−1 and Jacobian s L (1+t). It returns eight complete integrands. Only point values and coordinates enter training. On centered coordinates X,Y,Z each block represents

    L_i(X) = Σ_j a_ij ρ(w_ij X + b_ij)
    M_ik(Y) = Σ_l B_lik cos(α_l Y + β_l)
    R_kc(Z) = Σ_l C_lkc cos(γ_l Z + δ_l)
    F_c = scale_c Σ_ik L_i M_ik R_kc.

Each first-layer unit has its own bank of cosine, Gaussian or logistic responses. The other two banks are shared. Widths, rank limits, frequency ranges and batch sizes are in screen.PLAN. Parameters are randomly drawn in model.initialize and model.train. There are no prescribed neuron locations. No label tensor decomposition initializes the weights.

Blocks train sequentially on the remaining pointwise error. Each channel is divided by its maximum absolute training target. Raw initial parameters and axes agree across arms. Later residuals and scales depend on previous predictions and therefore need not agree. Each step uses the gradient of a robust loss with derivative e/(1+|e|/τ)^0.15, holding τ=mean(|e|)+1e−25 constant during that step. Stored histories report RMSE and held-out relative L2 error. They do not select checkpoints.

For the first bank, use a damped curvature step (JᵀJ+μI)d=Jᵀg on the trainable parameters, where J is the Jacobian of the block output and g the robust residual gradient. Limit the step by its largest entry and backtrack on the actual change of the nonlinear response. The dense weights use fractional powers of damped Gram matrices as gradient preconditioners and relative step caps. The shared scalar activations use adaptive first and second moments. All updates within a step use the same forward pass. No integral enters these updates.

## Controls and readout

| Arm | Trainable groups |
|---|---|
| full | All weights, offsets and slopes |
| phase | a,B,C and all offsets, holding slopes fixed |
| fixed | a,B,C only |
| frozen | C only |

The phase control distinguishes slope learning from phase adjustment, including the elementary equivalence of a shifted cosine and a sine/cosine combination at the same frequency. For Gaussian and logistic units the slope controls width, while the offset also moves the center. The tests concern these groups collectively.

For each scalar response integrate between −1/2 and 1/2. Use cos(b) sinc(w/2) for cosine, the endpoint difference of √π erf/2 divided by w for Gaussian, and the softplus difference divided by w for logistic. The zero-slope limit is the constant response. Contract the integrated activations with the trained weights and sum the blocks. The readout has no callback to the target.

Every full-model channel at every seed must reach ten relative digits. For each of the three controls require mean paired gain at least one digit and a positive lower bound of the two-sided 95% Student interval over seed-level gains. Near machine precision requires separate review. These are necessary filters. They do not exclude approximate projection, a direct fit in disguise, or dependence on earlier locked blocks. Those issues require structural review before admission.
