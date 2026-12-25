# Trainable quantum product network for eight meson integrals

The directory retains its historical name. The current model uses stratified
random inputs. The previous Sobol model and logs are in the mirror's
`original/` folder. Its source is available in revision `54b31e7`.

## Reproduction

Use JDK 23, a Kotlin compiler supporting JVM target 22, and the local
Yesterday 1.0.0 simulator JAR (override with absolute `YESTERDAY_JAR`).
Put the same JDK on PATH and in JAVA_HOME. The default matrix backend is
Apple Accelerate. Set `BLAS_LIB` to an absolute path to a compatible LP64
CBLAS library on other systems. The native call only multiplies dense
matrices for forward and reverse propagation.

Run both commands in order in this directory.

```sh
./run.sh
./run.sh --score
```

Training always initialises the four models from scratch. It overwrites
their checkpoints and logs. Scoring is a separate invocation that rebuilds
normalisation statistics from saved input coordinates and model parameters,
checks the saved corner estimates by replaying the forward pass, then opens
the finite-cutoff references. Rerun scoring after each training run to refresh
the score files. Neither process loads the previous Sobol network.

## Physical inputs

As in research/physics.py, t = exp(log(81) w) − 1 and the cutoff is 80.
Use the simplex coordinates α₁ = u and α₂ = (1−u)v directly. This removes
the former Korobov reparameterisation and its two weights. The remaining
Jacobian is (1−u) log(81) (1+t). The eight channels and reference integrals
are unchanged. Performance comparisons include this change of coordinates.

## Architecture

Three independent branches have 60, 44 and 46 two-qubit neurons.
A neuron applies Ry(θ) on wire 0, CX(0,1), Ry(β) on wire 0, and Ry(ω(x−½))
on wire 1. It returns the ZZ expectation. All θ, β and ω are randomly
initialised and updated by Adam. The initial slopes are stratified by neuron
index, with random offsets. There are no frozen neurons. The widths,
optimiser schedule and connectivity are hyperparameters.

Each neuron has just one input gate, so its exact response is
a cos(ω(x−½)) + b sin(ω(x−½)). Yesterday computes a and b with data angles
0 and π/2 after each update. This gives the input derivatives by the chain
rule. State and readout gradients use ±π/2 parameter shifts in Yesterday.
The model is classically simulable. No advantage from quantum hardware
or from entanglement is inferred.

Each branch decorrelates its derivative activations with two passes of
modified Gram–Schmidt and RMS scaling, differentiating through the operation.
These input-only batch statistics are recomputed as the neurons change.
They never use targets. The same linear transformations act on primitive
values. Subtract the value at zero from each neuron's primitive **before**
decorrelation. The mixed derivative is unchanged, and the primitive on
any lower face is identically zero. The initial unanchored prototype lost
precision when subtracting enormous unconstrained offsets in the corner
sum. Anchoring fixed readout without changing the training objective.

The product layer multiplies one normalised neuron from each branch.
Each of eight outputs has its own 60 × 44 × 46 array of trainable weights.
The network has 450 circuit parameters and 971,520 classical output weights.
The product structure allows efficient batched multiplication. It also
makes this model much larger than the original network, and the number of
output weights grows multiplicatively with dimension.

## Training and checks

Each seed defines a fresh stratified random training set with more points
near the endpoints. Its Cartesian product contains 120 × 88 × 92 points.
Each loss term compares a mixed derivative with one integrand value.
The pseudo-Huber loss sqrt(1+e²)−1 has derivative e/sqrt(1+e²).
A fresh random mask includes each point-channel pair with probability 0.75
on each step. Gradients are rescaled by the inclusion probability.
The branch parameters use Adam with exponential learning-rate decay.
Output weights use SGD with rate 0.75. All groups update jointly for 160
steps. No regression solver, quadrature weights, integral labels, analytic
integration of harmonics or residual corrections are used. The answer
comes from the alternating sum of network outputs at the eight corners.

The data layout is a tensor product, and the learned neurons are sinusoidal.
Feature decorrelation and the large linear head make this related to
spectral approximation. Small residuals put the loss in its nearly quadratic
regime. The experiment establishes the accuracy of this trained model,
without establishing whether learning the frequencies is essential.

* Audit.kt checks backpropagation by finite differences on a small network.
  Each trained neuron also checks its input derivative against shifted circuits.
* training.csv logs RMSE before each update and validation relative L2 every
  five steps. The validation points guided pilot architecture choices.
* parameter-audit.csv counts changed parameters relative to random initialisation.
* reset.csv evaluates a separate 57³ test set with trained parameters,
  with θ and β reset, then with all three branch parameters reset. This
  intervention keeps the learned head and recomputes input statistics.
* model.npz stores the trainable parameters, coordinates for normalisation,
  estimates and test residuals. run.json records training metadata.
* integrals.csv reports each relative error and −log10(error). summary.csv
  reports minimum, mean and maximum digits and the largest relative error
  for each seed. No averaging across models enters the integral estimates.

## Recorded experiment

The first three seeds were used in the readout diagnosis. Seed 42 was
added after the lower-face correction. All four were subsequently trained
from scratch with the same corrected code. Across the 32 comparisons with
the saved finite-cutoff references, the largest relative discrepancy was
2.536e-14 (rounded up). The mean of the per-channel relative L2 test errors
was 2.65e-13. Resetting only θ and β increased it to 0.0357. All 971,970
parameters changed in each run. The reset test measures dependence of the
saved predictors on their final angles, not the accuracy of a separately
trained model with fixed angles.
