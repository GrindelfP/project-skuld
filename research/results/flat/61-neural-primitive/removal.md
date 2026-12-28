# Removal audit

These are retrospective comparisons on the original problems. The benchmark was already known.
Original prediction SHA-256 is `8d46ccadc5ed0263a25e9cbcff1f8948fccb3e23f8e8ace6d1510745547de3be`. All seed, point and batch hashes match.
Both iterative fits use the same initial dictionary. The coefficients run starts from the folded initial linear model, zero starts from zero. The affine diagnostics use realized displacements.
QR retained 78 to 79 columns including the constant. Both iterative controls kept all 435.
Error bounds use the original binary-constant enclosures and are rounded up. The CSV gives integer multiples of 1e-24.
The paired differences are computed over six seed averages. Near-roundoff raw digits are descriptive.
The stage estimates use endpoints in a 2049-point evaluation. Floating-point rounding may differ from a two-point pass.

## T = 80

| Fit or stage | Min / mean / max relative digits | ≥10 digits | Error bound | Full minus control ± SD [95% CI] |
|---|---|---|---|---|
| full | 13.82626 / 14.81283 / 17.02035 | 48/48 | 1.4919E-14 | — |
| polynomial | 14.75182 / 15.22941 / 17.02035 | 48/48 | 1.7709E-15 | -0.41658 ± 0.45646 [-0.89561, 0.06245] |
| coefficients | 14.11340 / 15.03405 / 17.77346 | 48/48 | 7.7019E-15 | -0.22121 ± 0.30110 [-0.53720, 0.09477] |
| zero | 14.09490 / 14.82164 / 16.30747 | 48/48 | 8.0372E-15 | -0.00881 ± 0.73548 [-0.78065, 0.76302] |
| dictionary_ls | 11.79649 / 12.65671 / 14.08965 | 48/48 | 1.5978E-12 | 2.15612 ± 0.52332 [1.60693, 2.70531] |
| actual_1 | 7.80405 / 8.50288 / 10.05489 | 1/48 | 1.5702E-8 | — |
| affine_1 | 1.31004 / 1.96842 / 2.84751 | 0/48 | 4.8974E-2 | — |
| actual_2 | 10.62651 / 11.63173 / 13.72426 | 48/48 | 2.3632E-11 | — |
| affine_2 | 10.24249 / 11.60522 / 13.50839 | 48/48 | 5.7215E-11 | — |
| actual_3 | 12.37498 / 13.24154 / 14.40979 | 48/48 | 4.2172E-13 | — |
| affine_3 | 12.09512 / 13.13582 / 14.71189 | 48/48 | 8.0332E-13 | — |
| actual_4 | 13.82626 / 14.87673 / 17.77346 | 48/48 | 1.4919E-14 | — |
| affine_4 | 13.75911 / 14.68236 / 17.77346 | 48/48 | 1.7414E-14 | — |

| Stage | Median RMS before | Median RMS after | Median RMS affine | Relative defect min / median / max |
|---|---|---|---|---|
| 1 | 1.37 | 2.011e-08 | 0.0581 | 0.01188 / 0.04929 / 0.09574 |
| 2 | 2.011e-08 | 1.399e-11 | 1.873e-11 | 2.514e-05 / 0.0002229 / 0.007438 |
| 3 | 1.399e-11 | 2.386e-13 | 2.411e-13 | 0.0002693 / 0.001663 / 0.01175 |
| 4 | 2.386e-13 | 7.316e-15 | 8.516e-15 | 0.003038 / 0.0126 / 0.04677 |

## T = 76.5

| Fit or stage | Min / mean / max relative digits | ≥10 digits | Error bound | Full minus control ± SD [95% CI] |
|---|---|---|---|---|
| full | 13.93441 / 14.81723 / 16.04769 | 48/48 | 1.1631E-14 | — |
| polynomial | 14.66828 / 15.26577 / 17.23371 | 48/48 | 2.1465E-15 | -0.44854 ± 0.47362 [-0.94557, 0.04849] |
| coefficients | 14.27700 / 15.03744 / 16.04769 | 48/48 | 5.2845E-15 | -0.22021 ± 0.17010 [-0.39872, -0.04171] |
| zero | 14.39071 / 15.07969 / 16.97433 | 48/48 | 4.0672E-15 | -0.26246 ± 0.63510 [-0.92896, 0.40404] |
| dictionary_ls | 12.07004 / 12.75084 / 14.18827 | 48/48 | 8.5107E-13 | 2.06640 ± 0.48221 [1.56035, 2.57244] |
| actual_1 | 7.82882 / 8.54594 / 10.22830 | 1/48 | 1.4832E-8 | — |
| affine_1 | 1.30639 / 1.96329 / 2.54427 | 0/48 | 4.9387E-2 | — |
| actual_2 | 10.69234 / 11.69723 / 12.96886 | 48/48 | 2.0308E-11 | — |
| affine_2 | 9.98154 / 11.59563 / 14.63268 | 47/48 | 1.0435E-10 | — |
| actual_3 | 12.40854 / 13.36021 / 14.68920 | 48/48 | 3.9036E-13 | — |
| affine_3 | 12.20261 / 13.26813 / 14.94500 | 48/48 | 6.2719E-13 | — |
| actual_4 | 13.93441 / 14.83568 / 17.23371 | 48/48 | 1.1631E-14 | — |
| affine_4 | 13.90264 / 14.71459 / 15.80218 | 48/48 | 1.2513E-14 | — |

| Stage | Median RMS before | Median RMS after | Median RMS affine | Relative defect min / median / max |
|---|---|---|---|---|
| 1 | 1.315 | 2.042e-08 | 0.05834 | 0.01233 / 0.05022 / 0.09869 |
| 2 | 2.042e-08 | 1.211e-11 | 1.696e-11 | 2.253e-05 / 0.0001856 / 0.009307 |
| 3 | 1.211e-11 | 1.927e-13 | 1.943e-13 | 0.0002129 / 0.001274 / 0.01025 |
| 4 | 1.927e-13 | 6.772e-15 | 7.547e-15 | 0.003507 / 0.009713 / 0.03757 |
