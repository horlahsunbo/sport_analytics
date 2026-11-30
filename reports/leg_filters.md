# Which confident over legs fail?

Out-of-sample walk-forward predictions. `actual - expected` < 0 with a CI entirely below 0 means those legs land less often than the model says: a real reason to drop them.


## Over 2.5 legs the model rated >= 65%

### By line movement (2019-2025, 3,008 legs)

| over 2.5 price move (early -> kick-off)   |   legs |   model expected |   actual |   actual - expected | 95% CI           |
|:------------------------------------------|-------:|-----------------:|---------:|--------------------:|:-----------------|
| shortened > 5%                            |    407 |            0.692 |    0.749 |               0.057 | +0.012 to +0.102 |
| shortened 2-5%                            |    793 |            0.699 |    0.728 |               0.029 | -0.003 to +0.060 |
| steady (+-2%)                             |   1118 |            0.7   |    0.683 |              -0.016 | -0.041 to +0.012 |
| drifted 2-5%                              |    404 |            0.699 |    0.663 |              -0.035 | -0.081 to +0.008 |
| drifted 5-10%                             |    225 |            0.693 |    0.627 |              -0.067 | -0.136 to +0.001 |
| drifted > 10%                             |     61 |            0.688 |    0.492 |              -0.196 | -0.311 to -0.081 |

### By favourite type (2015-2025, 4,154 legs)

| fav                   |   legs |   model expected |   actual |   actual - expected | 95% CI           |
|:----------------------|-------:|-----------------:|---------:|--------------------:|:-----------------|
| no strong favourite   |   1130 |            0.684 |    0.659 |              -0.024 | -0.049 to +0.006 |
| strong away favourite |    608 |            0.696 |    0.707 |               0.011 | -0.025 to +0.046 |
| strong home favourite |   2416 |            0.707 |    0.72  |               0.013 | -0.005 to +0.028 |


## Over 1.5 legs the model rated >= 85%

### By line movement (2019-2025, 3,542 legs)

| over 2.5 price move (early -> kick-off)   |   legs |   model expected |   actual |   actual - expected | 95% CI           |
|:------------------------------------------|-------:|-----------------:|---------:|--------------------:|:-----------------|
| shortened > 5%                            |    491 |            0.871 |    0.908 |               0.038 | +0.012 to +0.061 |
| shortened 2-5%                            |    912 |            0.874 |    0.875 |               0.001 | -0.022 to +0.019 |
| steady (+-2%)                             |   1326 |            0.874 |    0.875 |               0.001 | -0.017 to +0.018 |
| drifted 2-5%                              |    489 |            0.873 |    0.883 |               0.01  | -0.023 to +0.037 |
| drifted 5-10%                             |    255 |            0.872 |    0.824 |              -0.048 | -0.095 to -0.006 |
| drifted > 10%                             |     69 |            0.871 |    0.783 |              -0.088 | -0.203 to +0.000 |

### By favourite type (2015-2025, 5,118 legs)

| fav                   |   legs |   model expected |   actual |   actual - expected | 95% CI           |
|:----------------------|-------:|-----------------:|---------:|--------------------:|:-----------------|
| no strong favourite   |   1809 |            0.867 |    0.862 |              -0.004 | -0.019 to +0.011 |
| strong away favourite |    525 |            0.87  |    0.882 |               0.012 | -0.021 to +0.038 |
| strong home favourite |   2784 |            0.879 |    0.889 |               0.01  | -0.003 to +0.021 |

## Weekend tickets 2019-2025: does re-checking odds before kick-off help?

| ticket                                                          |   weekends |   median odds |   won | win rate   |   avg legs landed | return per 1 staked   |
|:----------------------------------------------------------------|-----------:|--------------:|------:|:-----------|------------------:|:----------------------|
| 7 x over 2.5: top picks, no re-check (early odds)               |        315 |          9.86 |    27 | 8.6%       |              4.69 | -2%                   |
| 7 x over 2.5: top picks, drop legs drifted > 5% (kick-off odds) |        314 |          9.49 |    29 | 9.2%       |              4.75 | -8%                   |
| 5 x over 2.5: top picks, no re-check (early odds)               |        315 |          4.88 |    55 | 17.5%      |              3.41 | -10%                  |
| 5 x over 2.5: top picks, drop legs drifted > 5% (kick-off odds) |        314 |          4.65 |    54 | 17.2%      |              3.44 | -21%                  |
