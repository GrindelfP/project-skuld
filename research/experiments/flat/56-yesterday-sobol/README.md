# Yesterday QNN with shifted Sobol training points and weight averaging

Run `./run.sh` here with JDK 21+, kotlinc and the local Yesterday simulator
1.0.0 build. Override its location with an absolute `YESTERDAY_JAR`.
Use Apache Commons Math 3.6.1 from the local Maven cache or set MATH_JAR
to its absolute path. Only SobolSequenceGenerator is used from this package.
Use `./run.sh --smoke` for eight units and 20 steps in a separate folder.
Rerunning either profile replaces its files. No Python runtime is used.

## Network

The single hidden layer has 96 independent three-wire circuits. Each applies
Ry(θ₀), CX(0,1), Ry(θ₁), CX(1,2), Ry(θ₂), then one data rotation Ry(aⱼ)
on each wire. For input coordinate uⱼ the angle is atan(zⱼ) − π/2, where
zⱼ = exp(ρⱼ)(uⱼ − cⱼ). The neuron output is the expectation of Z⊗Z⊗Z.
Eight linear heads share the hidden layer. There are 1,632 trainable scalars
(288 state angles, 288 centres, 288 log inverse widths and 768 weights).
The network implementation is in [QuantumPrimitive.kt](QuantumPrimitive.kt).

Training minimises the mean squared difference between mixed third derivatives
and the eight pointwise targets, divided channelwise by the target RMS from
2,048 separate points. The physical inputs match the Korobov and logarithmic
maps and the finite cutoff in research/physics.py. No target integral enters
scaling, parameter updates, stopping or model selection.

Adam takes 10,240 steps on batches of 256 shifted Sobol points. Initial rates
for the four groups above are 0.012, 0.004, 0.008 and 0.0009 with cosine
decay. Use the mean of the last 512 parameter vectors (four for smoke). Seed 42 initialises the network,
43 generates scaling points, 44 shifts all Sobol points modulo one, 5678 generates the fixed validation
set (4,096), and 9876 generates the final test set (16,384).

## Exact-state differentiation

In the Heisenberg picture the data rotation maps Z to Z cos(a) − X sin(a).
Its input derivative is exp(ρ)(Z − zX)/(1+z²)^(3/2). Taking one derivative
on each wire gives a tensor product. Its eight Pauli expectations are computed
from the same Yesterday state for all points in a batch. This identity avoids
repeating state preparation at every point. Every update recomputes the state
and uses ±π/2 parameter shifts in Yesterday for the three state angles.
Other gradients use the chain rule. No spectral regression or linear solve
is involved. All measurements are noiseless simulator expectations.

A two-unit audit checks every parameter against central differences of a
scalar projection through complete circuits with shifted data angles.
A separate check compares the trained network's mixed derivative with
direct input shifts. Final integration uses complete Yesterday circuits at
the eight cube corners. Only after saving the model and estimates does
Output.kt read the finite-cutoff references.

## Saved artifacts

The mirrored results contain training.csv (per-step loss, occasional mean
validation relative L2 and state angle displacement), run.json (configuration,
audit and scores), model.npz (rows θ, c, ρ, weights in that order, channel
scales and estimates), and integrals.csv (final digits and pointwise test
relative L2 under the legacy column validation_relative_l2). Multiply each
linear output by its stored scale to recover physical units.

After the full run, `./run.sh --audit` reloads the saved model and evaluates
test residuals before and after resetting only the 288 state angles to their
initial values. The output is angle-audit.csv. This checks dependence on
the learned angles with all other parameters held fixed. It does not compare
to a separately retrained classical model or a retrained frozen-angle model.

parameter-audit.csv records counts and L2 distances from initialisation
for all parameter groups. The last validation row uses the averaged parameters.
Batch losses always describe the parameters before each Adam update.

## Comparison with the previous Yesterday QNN

The primary metric is the arithmetic mean of the eight absolute relative
errors. Both runs used seed 42 and the same reference values.

| Metric | Previous | This run |
|---|---:|---:|
| Mean relative error | 4.18619e-4 | 6.36536e-5 |
| Maximum relative error | 1.04666e-3 | 2.03231e-4 |
| Minimum / mean / maximum relative digits | 2.980 / 3.535 / 4.337 | 3.692 / 4.546 / 5.647 |
| Mean test relative L2 | 0.01895 | 0.00928 |
| Elapsed seconds inside JVM | 22.41 | 39.06 |

The wider layer, larger training budget, sampling and averaging changed
together. The comparison does not isolate their individual effects.
