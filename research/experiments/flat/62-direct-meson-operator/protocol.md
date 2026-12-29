# Protocol before opening the holdout

Only the **training tasks** and **validation tasks** furnish labels during development.
The author explicitly permits independent labels for class T. No condition here
permits training on the answers to the tasks under evaluation.

## Claim

One frozen feedforward model takes the pair $(M,Q)$ describing the physical graph.
The three masses equal $M$, $PP=-Q$, both external virtualities equal
$-0.14^2$, and the endpoint is 80. The two inputs determine the integrands for
all eight fixed channels. The descriptor is injective for each fixed channel
on this domain. In the log kernel a change gives
$-t\Delta(M^2)+t^2\alpha_1\alpha_2\Delta Q/(1+t)$.
Varying the spatial product and then $t$ identifies both coefficients.
Units are those of the repository. This tests interpolation within a family,
not extrapolation, arbitrary kernels or the infinite limit.

We tested several widths, nonlinearities, gains, loss weights and sequential
corrections on development data. The initial box had half-widths .06 and .19.
It did not reach the desired worst-case accuracy in our pilots. We elected
to test the smaller, still two-dimensional, box
$[.27,.33]\times[.395,.585]$. Training and validation omit the open central
rectangle $|M-.30|<.0036$, $|Q-.49|<.0456$. There are 1024 training and 256
validation functions per distinct channel. All channels stay together.
Use the deterministic splits in cases.py. Check disjointness also against
the pilot data on the larger domain. The original eight integrals were known
historically. They are a separate **test**, excluded from development.
The blind test consists of 96 new parameter pairs outside the gap, 32 new
pairs inside the gap, and the four corners. Report these separately and pooled.

## Mechanism and comparisons

Two branches, each affine → sine → affine → activation → affine,
use sinh and sine respectively as second activation. Branch outputs share
one linear readout with scale factors 1 and 0.000006. Their sum, times
fixed units, predicts six distinct integrals. Repeat symmetric entries.
No nodes, evaluations of the integrand, integral estimates, hidden fits or
migration of the training labels are required to apply the frozen model.
The second branch learns the discrepancy of the first on **training labels**.
Joint refinement then updates both. There is no numerical residual integral.

Use seeds 1163, 2371, 3541, 4721, 5843, 6971. No seed selection.
Use all weights in model.py, the two warm starts and joint refinement
in optimize.py. Use identical data, initial weights, iteration limits and
stopping test with only the readout enabled in frozen. Also fix first
layers or replace each level of nonlinearity in turn with the identity
and retrain. Run unconstrained direct least squares controls for all head
features, all hidden activations plus inputs and intercept, and the entire
initial parameter Jacobian. Include a deliberately larger regression on
all free derivative paths. Also check the wider initialization gains from
pilots, in which this expanded regression was competitive. The uniform
first-layer gain .24 is a development choice informed by these comparisons.
Compare direct polynomial fits of total degrees 12, 13, 14 and 18. Use
validation to choose the SVD thresholds and weighting for regression controls.
Disclose successful alternatives. Distinguish deletion of the actual neural
mechanism from substitution of a different approximation family or relaxation
of all parameter sharing. Success of a comparable direct removal or unresolved
algorithmic equivalence precludes an affirmative classification.

## Acceptance

Fix predictions before using external references. For each seed require
relative error at most $10^{-10}$ for **every** channel in the original
test and all three new sets. Use upper bounds including reference uncertainty.
Report minimum, mean and maximum of minus log10 relative error. Use six
unique channels for the primary paired comparison, also report all eight.
For the contribution of training require the lower endpoint of the two-sided
95% Student interval for the paired mean gain over frozen across seeds
to exceed 1 digit on the blind set. This is an experiment-specific choice.
The inference unit is a random initialization for this fixed task sample.
Assess mechanism, contribution and accuracy separately.
