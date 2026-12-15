# What the models add over the vendor's history

Main test setup (train before T as of T, test = POs created from T; Uno's C at tau, MAE-PO as in `models.md`). `vendor history` = the vendor's own Kaplan-Meier curve on the train set (vendors with at least 30 train items at the landmark; others get their category's curve). Read after selection: nothing here changes a choice. Not quite even: the model reads vendor_slow_rate as of each test item, the vendor curves are frozen at T (as served, the model's C drops by at most 0.002: `serving_test_gap.md`).

`mae_paid_days` / `within_7_paid` = items paid within 90 days, |predicted median (clipped at 90) - actual|. `share_median_past_90` = all test items whose predicted median is past day 90 (their MAE-PO error is near zero whenever they are not paid within 90 days, which flatters MAE-PO).

| landmark | candidate | n_test | tau | uno_c | mae_po | mae_paid_days | within_7_paid | share_median_past_90 |
|---|---|---|---|---|---|---|---|---|
| L0 | km per category | 46698 | 60.000 | 0.510 | 21.367 | 32.234 | 0.123 | 0.066 |
| L0 | vendor history | 46698 | 60.000 | 0.899 | 8.636 | 10.134 | 0.483 | 0.373 |
| L0 | selected (cox) | 46698 | 60.000 | 0.808 | 14.400 | 19.848 | 0.232 | 0.358 |
| L1 | km per category | 40754 | 60.000 | 0.517 | 22.712 | 22.351 | 0.171 | 0.000 |
| L1 | vendor history | 40754 | 60.000 | 0.867 | 10.491 | 9.473 | 0.511 | 0.251 |
| L1 | selected (aft) | 40754 | 60.000 | 0.780 | 15.388 | 13.897 | 0.350 | 0.194 |
| L2 | km per category | 34987 | 60.000 | 0.508 | 25.098 | 20.713 | 0.113 | 0.000 |
| L2 | vendor history | 34987 | 60.000 | 0.820 | 11.790 | 10.281 | 0.465 | 0.180 |
| L2 | selected (cox) | 34987 | 60.000 | 0.794 | 14.976 | 12.200 | 0.389 | 0.084 |

## Selected model minus vendor history (95% bootstrap: whole POs, whole vendors)

C gain > 0 and MAE gain > 0 = the model is better.

| landmark | selected | share_with_own_vendor_curve | c_gain_over_vendor | mae_gain_over_vendor_days | c_gain_lo_PO | c_gain_hi_PO | mae_gain_lo_PO | mae_gain_hi_PO | c_gain_lo_vendor | c_gain_hi_vendor | mae_gain_lo_vendor | mae_gain_hi_vendor |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L0 | cox | 0.949 | -0.091 | -5.764 | -0.105 | -0.078 | -6.292 | -5.233 | -0.128 | -0.063 | -7.934 | -4.203 |
| L1 | aft | 0.952 | -0.087 | -4.897 | -0.102 | -0.074 | -5.442 | -4.384 | -0.140 | -0.055 | -6.521 | -3.425 |
| L2 | cox | 0.958 | -0.025 | -3.187 | -0.034 | -0.017 | -3.634 | -2.719 | -0.059 | 0.000 | -4.496 | -2.068 |
