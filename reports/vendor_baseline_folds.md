# Selection folds with the vendor-history baseline as a candidate

Folds 2 and 3 (events before T), tau = 60, as the original selection. Order: KM per category -> vendor history -> the selected model; C6 (both CI lower bounds > 0 in both folds). Asked after the main test showed the vendor baseline: reported, not used to change the served models.

## What C6 picks

| landmark | selected_before | with_vendor_history |
|---|---|---|
| L0 | cox | vendor history |
| L1 | aft | vendor history |
| L2 | cox | vendor history |

## Gains (95% PO bootstrap; MAE gain relative to the base)

| fold | landmark | base | candidate | c_base | c_candidate | c_gain_lo | c_gain_hi | mae_base | mae_candidate | mae_gain_lo | mae_gain_hi | leak_alarm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | L0 | km | vendor history | 0.513 | 0.879 | 0.359 | 0.374 | 19.430 | 9.023 | 0.516 | 0.554 | False |
| 2 | L0 | vendor history | cox | 0.879 | 0.761 | -0.130 | -0.106 | 9.023 | 14.476 | -0.670 | -0.542 | False |
| 2 | L0 | km | cox | 0.513 | 0.761 | 0.238 | 0.261 | 19.430 | 14.476 | 0.240 | 0.269 | False |
| 2 | L1 | km | vendor history | 0.516 | 0.826 | 0.300 | 0.317 | 21.041 | 10.643 | 0.476 | 0.507 | False |
| 2 | L1 | vendor history | aft | 0.826 | 0.756 | -0.078 | -0.062 | 10.643 | 14.554 | -0.403 | -0.326 | False |
| 2 | L1 | km | aft | 0.516 | 0.756 | 0.229 | 0.250 | 21.041 | 14.554 | 0.290 | 0.326 | False |
| 2 | L2 | km | vendor history | 0.514 | 0.761 | 0.237 | 0.257 | 25.705 | 15.022 | 0.392 | 0.435 | False |
| 2 | L2 | vendor history | cox | 0.761 | 0.672 | -0.100 | -0.077 | 15.022 | 23.567 | -0.621 | -0.507 | False |
| 2 | L2 | km | cox | 0.514 | 0.672 | 0.148 | 0.167 | 25.705 | 23.567 | 0.063 | 0.107 | False |
| 3 | L0 | km | vendor history | 0.509 | 0.864 | 0.333 | 0.372 | 25.393 | 10.983 | 0.532 | 0.592 | False |
| 3 | L0 | vendor history | cox | 0.864 | 0.774 | -0.107 | -0.071 | 10.983 | 16.509 | -0.579 | -0.419 | False |
| 3 | L0 | km | cox | 0.509 | 0.774 | 0.242 | 0.289 | 25.393 | 16.509 | 0.328 | 0.373 | False |
| 3 | L1 | km | vendor history | 0.518 | 0.814 | 0.276 | 0.313 | 24.662 | 13.414 | 0.424 | 0.488 | False |
| 3 | L1 | vendor history | aft | 0.814 | 0.755 | -0.089 | -0.035 | 13.414 | 16.641 | -0.298 | -0.187 | False |
| 3 | L1 | km | aft | 0.518 | 0.755 | 0.205 | 0.265 | 24.662 | 16.641 | 0.284 | 0.361 | False |
| 3 | L2 | km | vendor history | 0.506 | 0.806 | 0.277 | 0.325 | 25.314 | 14.310 | 0.391 | 0.475 | False |
| 3 | L2 | vendor history | cox | 0.806 | 0.804 | -0.019 | 0.014 | 14.310 | 16.308 | -0.188 | -0.093 | False |
| 3 | L2 | km | cox | 0.506 | 0.804 | 0.274 | 0.324 | 25.314 | 16.308 | 0.298 | 0.404 | False |
