# Relative correct digits

| Task | Training | Min | Mean | Max |
|---|---|---:|---:|---:|
| wave | full | 8.48755 | 9.25980 | 12.16280 |
| wave | frozen | 0.03314 | 0.15478 | 0.23423 |
| wave | features | 8.74721 | 9.15151 | 9.64532 |
| gauss | full | 4.09894 | 4.74334 | 5.78192 |
| gauss | frozen | 0.61965 | 1.27402 | 1.81304 |
| gauss | features | 4.14322 | 4.86938 | 6.44750 |
| fresh | full | 9.17852 | 9.30223 | 9.42319 |
| rational | full | 9.41862 | 9.74591 | 10.31349 |
| smooth-80 | full | 8.50555 | 9.03988 | 10.01733 |
| smooth-80 | frozen | 0.04457 | 0.13637 | 0.33981 |
| smooth-80 | features | 8.31542 | 9.16298 | 10.47737 |
| smooth-67 | full | 8.48785 | 8.93118 | 9.52313 |
| smooth-67 | frozen | 0.03970 | 0.13560 | 0.34888 |
| smooth-67 | features | 8.47648 | 9.35900 | 13.01523 |
| smooth-rational | full | 8.89064 | 9.23164 | 9.52164 |
| smooth-combined | full | 8.50476 | 8.85050 | 9.68068 |

**wave, full minus frozen**. S = 9.10502, seed SD = 0.74762, Student 95% CI [7.91538, 10.29465]. Wins 32/32.

Mean paired gains for I₁ through I₈ are 9.6868, 9.0013, 9.2285, 8.7630, 9.2204, 8.9711, 9.2358, 8.7333.

**wave, full minus features**. S = 0.10829, seed SD = 0.86599, Student 95% CI [-1.26969, 1.48627]. Wins 10/32.

Mean paired gains for I₁ through I₈ are 0.4482, 0.0126, 0.2519, 0.0006, 0.0140, -0.0433, 0.2549, -0.0727.

**gauss, full minus frozen**. S = 3.46932, seed SD = 0.18672, Student 95% CI [3.17221, 3.76643]. Wins 32/32.

Mean paired gains for I₁ through I₈ are 4.0473, 3.3207, 3.3878, 3.1716, 3.8733, 3.3280, 3.4752, 3.1506.

**gauss, full minus features**. S = -0.12605, seed SD = 0.45579, Student 95% CI [-0.85131, 0.59922]. Wins 14/32.

Mean paired gains for I₁ through I₈ are 0.1336, 0.0509, -0.1672, -0.3125, -0.0137, 0.0705, -0.6112, -0.1587.

**smooth-80, full minus frozen**. S = 8.90351, seed SD = 0.27519, Student 95% CI [8.46563, 9.34139]. Wins 32/32.

Mean paired gains for I₁ through I₈ are 8.9091, 8.7692, 8.8878, 8.8302, 8.7918, 9.0837, 9.0354, 8.9209.

**smooth-80, full minus features**. S = -0.12310, seed SD = 0.33174, Student 95% CI [-0.65098, 0.40477]. Wins 13/32.

Mean paired gains for I₁ through I₈ are -0.0798, -0.3051, 0.0940, -0.0060, -0.2159, -0.0627, -0.1079, -0.3014.

**smooth-67, full minus frozen**. S = 8.79558, seed SD = 0.29000, Student 95% CI [8.33413, 9.25704]. Wins 32/32.

Mean paired gains for I₁ through I₈ are 8.9215, 8.8226, 8.7297, 8.7127, 8.7404, 8.8977, 8.7821, 8.7579.

**smooth-67, full minus features**. S = -0.42782, seed SD = 0.54966, Student 95% CI [-1.30245, 0.44681]. Wins 8/32.

Mean paired gains for I₁ through I₈ are -0.3804, -0.2479, -0.4569, -0.3744, -0.1670, -0.2100, -0.5137, -1.0723.

The cutoff-71, rational and combined checks each use a single initialization. Values near double precision are resolution-limited.
