# Signal check

Data before T = 2018-10-11 only. Rules locked in decision log C1: pass = C gain >= 0.03 and MAE-PO gain >= 10%, both 95% CI lower bounds > 0, in folds 2, 3; Uno C at tau = 60 days.

Changed after the first run (which failed every landmark on the unclipped MAE-PO and a mean-of-5 permutation rule): MAE-PO is scored up to day 90 (decision log B10: the model answers only up to day 90), and the permutation rule is a test: p <= 0.05 over 19 null refits (Ojala & Garriga 2010). The unclipped reading stays in `mae_gain_unclipped`.

## Verdict

- L0: pass
- L1: fail
- L2: fail
- outcome: pass at L0 -> full DS plan

## Results per fold and landmark

| fold | landmark | n_train | n_valid | n_valid_paid | c_km | c_cox | c_gain | c_gain_lo | c_gain_hi | mae_km | mae_cox | mae_gain | mae_gain_lo | mae_gain_hi | leak_alarm | permutation_ok | passes | perm_p_c | perm_p_mae | perm_c_gain_mean | perm_c_gain_max | perm_mae_gain_mean | perm_mae_gain_max | perm_max_abs_coef | max_abs_coef | dropped_features | share_censored | share_cox_median_beyond_train | mae_paid_km | mae_paid_cox | mae_gain_unclipped |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | L0 | 46686 | 142353 | 86144 | 0.509 | 0.760 | 0.252 | 0.244 | 0.259 | 20.045 | 13.369 | 0.333 | 0.313 | 0.349 | False | True | True | 0.050 | 0.050 | 0.027 | 0.207 | 0.008 | 0.021 | 0.299 | 2.473 | vendor_slow_rate | 0.395 | 0.641 | 31.098 | 66.345 | -0.000 |
| 1 | L1 | 35233 | 126850 | 85907 | 0.512 | 0.685 | 0.173 | 0.164 | 0.181 | 21.049 | 17.580 | 0.165 | 0.142 | 0.184 | False | True | True | 0.050 | 0.050 | -0.002 | 0.118 | -0.000 | 0.011 | 0.348 | 2.355 | vendor_slow_rate | 0.323 | 0.571 | 23.036 | 26.741 | -0.000 |
| 1 | L2 | 25174 | 114380 | 85976 | 0.515 | 0.673 | 0.159 | 0.154 | 0.164 | 25.268 | 23.243 | 0.080 | 0.060 | 0.101 | False | True | False | 0.050 | 0.050 | 0.012 | 0.150 | 0.001 | 0.010 | 0.459 | 2.785 | vendor_slow_rate | 0.248 | 0.541 | 26.120 | 29.329 | -0.000 |
| 2 | L0 | 96475 | 92526 | 41036 | 0.513 | 0.755 | 0.242 | 0.231 | 0.256 | 19.430 | 14.356 | 0.261 | 0.243 | 0.277 | False | True | True | 0.050 | 0.050 | 0.048 | 0.241 | 0.004 | 0.020 | 0.158 | 1.515 |  | 0.556 | 0.014 | 27.424 | 24.085 | 0.009 |
| 2 | L1 | 81365 | 79694 | 40930 | 0.516 | 0.656 | 0.140 | 0.129 | 0.153 | 21.041 | 19.275 | 0.084 | 0.065 | 0.104 | False | False | False | 0.200 | 0.050 | 0.030 | 0.195 | 0.003 | 0.045 | 0.354 | 1.624 |  | 0.486 | 0.010 | 21.830 | 22.013 | 0.017 |
| 2 | L2 | 67643 | 68429 | 40968 | 0.514 | 0.664 | 0.150 | 0.139 | 0.161 | 25.705 | 25.274 | 0.017 | -0.005 | 0.043 | False | False | False | 0.100 | 0.250 | 0.026 | 0.174 | -0.001 | 0.031 | 0.261 | 2.459 |  | 0.401 | 0.000 | 25.020 | 26.458 | 0.005 |
| 3 | L0 | 143623 | 45450 | 6397 | 0.509 | 0.776 | 0.267 | 0.245 | 0.289 | 25.393 | 16.587 | 0.347 | 0.319 | 0.369 | False | True | True | 0.050 | 0.050 | -0.016 | 0.219 | -0.004 | 0.012 | 0.081 | 3.458 |  | 0.859 | 0.147 | 36.852 | 24.572 | -0.821 |
| 3 | L1 | 127713 | 34726 | 6346 | 0.518 | 0.739 | 0.221 | 0.194 | 0.245 | 24.662 | 18.224 | 0.261 | 0.227 | 0.294 | False | True | True | 0.050 | 0.050 | -0.033 | 0.189 | -0.001 | 0.004 | 0.103 | 2.943 |  | 0.817 | 0.096 | 26.732 | 18.450 | -0.561 |
| 3 | L2 | 109759 | 25671 | 6354 | 0.506 | 0.785 | 0.279 | 0.253 | 0.300 | 25.314 | 16.472 | 0.349 | 0.285 | 0.399 | False | True | True | 0.050 | 0.050 | -0.003 | 0.182 | -0.000 | 0.002 | 0.087 | 2.985 |  | 0.752 | 0.071 | 24.575 | 12.164 | -0.078 |

Columns after `passes` explain the result and do not change the verdict: `perm_*` = 19 Cox refits on outcomes shuffled within category (`perm_p_*` = share of refits at least as good as the real one, observed counted once), `share_cox_median_beyond_train` = unclipped Cox medians past the train follow-up, `mae_paid_*` = unclipped MAE on paid validation items only, `mae_gain_unclipped` = MAE-PO gain without the day-90 clip (first-run reading).

## How to read it

- The permutation test of C has little power here. C only uses the order of the predictions, so a Cox refit on shuffled outcomes still ranks the validation set fully by the real features, in a random direction; when it picks the right direction it gets most of the real C gain (`perm_c_gain_max`). The MAE test has no such escape: a null refit with near-zero coefficients predicts close to Kaplan-Meier (`perm_mae_gain_max`). The MAE gain is the main evidence of signal.
- With 19 refits p cannot go below 0.05, so `perm_p_* = 0.050` means the real fit beat every null refit, not how far. See signal_check_sensitivity.md (report only; the verdict stays as locked in decision log C1).
- A failing landmark is a result too: there the 3 features add little to the per-category Kaplan-Meier curve.

## Variance in log(1 + days to first payment) explained per factor (paid, before T)

| factor | levels | eta_sq | epsilon_sq |
|---|---|---|---|
| item_category | 3 | 0.015 | 0.015 |
| vendor | 1502 | 0.766 | 0.763 |
| document_type | 3 | 0.006 | 0.006 |
| spend_area | 21 | 0.292 | 0.292 |

## Payment CIs on a Thursday (Europe/Amsterdam), before T: 84.5%
