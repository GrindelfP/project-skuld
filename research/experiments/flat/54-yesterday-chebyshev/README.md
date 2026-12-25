# Four-qubit Chebyshev primitives with Yesterday

The entire computation runs on the JVM. Use JDK 21+ and kotlinc with JVM 21
support. The launcher compiles the Kotlin sources into a temporary JAR.
It uses the local Yesterday 1.0.0 simulator build and Apache Commons Math
3.6.1 from the local Maven cache for SVD. Override either location with
`YESTERDAY_JAR` or `MATH_JAR` (absolute paths). No downloads are performed.

From this directory run one of the following commands.

```sh
./run.sh --smoke
./run.sh
```

Smoke uses 10³ training
points, 6³ modes and 32 independent validation points. The full run uses
80 × 64 × 64 training points, 64 × 48 × 48 modes and 512 validation points.
Meson.kt evaluates all eight channels using the equations from research/physics.py
with its original coordinate maps and finite cutoff.

## Model

For degrees i,j,k starting at 1, the three data wires receive Ry rotations
with angles i acos(2u₁−1), j acos(2u₂−1), k acos(2u₃−1). The fourth receives
Ry(θ). Three CNOTs accumulate parity on the fourth wire. Its Z expectation
is cos(θ) times the product of the three Chebyshev polynomials T.
Use exact state-vector probabilities throughout.

Define pᵢ(u) = Tᵢ(2u−1)/(2i). Each primitive is a linear combination of
pᵢ pⱼ pₖ. Its mixed derivative uses pᵢ′(u) = Uᵢ₋₁(2u−1), with U the
second-kind Chebyshev polynomial. Yesterday evaluates each derivative
column using two shifted circuits, caching the three axis matrices.
Interior Chebyshev nodes keep the derivative of acos finite.

The fit minimises unweighted pointwise squared mixed-derivative residuals.
Separable least squares along each axis solves the full tensor problem
without assembling a Kronecker matrix. For each mode take the maximum
absolute coefficient over channels as its scale and encode each signed
coefficient divided by that scale as cos(θ). This is a closed-form
reparameterisation of classical spectral regression. It does not test
a single deep variational circuit, shot noise or quantum speedup.

At readout, even modes cancel exactly. For every remaining mode and channel
Yesterday evaluates all eight corners. The driver applies the scale and
normalisation, sums contributions and checks the answer against the algebraic
corner difference 1/(ijk) per unit coefficient. This check uses no references.

## Outputs

The mirror contains `model.npz` (coefficients and estimates), `integrals.csv`
(per-channel scores and held-out relative L2 defects) and `run.json`
(configuration, design condition numbers, circuit count, elapsed time,
minimum, mean and maximum relative digits). Smoke outputs live in a separate
`smoke/` subdirectory. Rerunning a profile replaces its previous outputs.
The driver opens the saved precision-water-volume references only after
saving the estimates. The diagnostic compares the same finite-cutoff problem.
