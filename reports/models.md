# Landmark models: KM vs Cox (Fine-Gray) vs AFT

Rules locked before the results (decision log C4, C6): one model per landmark, 3-way categories only (2-way keeps Kaplan-Meier, C2). A model replaces the current choice only when the 95% PO-bootstrap CI of both gains (Uno's C and MAE-PO clipped at day 90) is above 0 in folds 2, 3; order KM -> Cox -> AFT -> xgbse (the ML challenger), so the simpler model wins a tie. Folds use tau = 60 days and data before T = 2018-10-11 only; 200 bootstrap draws.

## Selected model per landmark

- L0: **cox**
- L1: **aft**
- L2: **cox**

## Fold comparisons (decide the selection)

`mae_gain` = (MAE base - MAE candidate) / MAE base. `leak_alarm` = candidate C > 0.90 or MAE gain vs KM > 60% (C1).

| fold | landmark | base | candidate | c_gain | c_gain_lo | c_gain_hi | mae_gain | mae_gain_lo | mae_gain_hi | c_base | c_candidate | leak_alarm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | L0 | km | cox | 0.249 | 0.235 | 0.259 | 0.255 | 0.239 | 0.269 | 0.513 | 0.761 | False |
| 2 | L0 | km | aft | 0.204 | 0.188 | 0.216 | 0.180 | 0.161 | 0.196 | 0.513 | 0.716 | False |
| 2 | L0 | km | xgbse | 0.232 | 0.219 | 0.243 | 0.132 | 0.120 | 0.145 | 0.513 | 0.745 | False |
| 2 | L0 | cox | aft | -0.045 | -0.052 | -0.040 | -0.101 | -0.113 | -0.088 | 0.761 | 0.716 | False |
| 2 | L0 | cox | xgbse | -0.016 | -0.027 | -0.005 | -0.165 | -0.187 | -0.139 | 0.761 | 0.745 | False |
| 2 | L0 | aft | xgbse | 0.029 | 0.018 | 0.040 | -0.058 | -0.083 | -0.027 | 0.716 | 0.745 | False |
| 2 | L1 | km | cox | 0.157 | 0.143 | 0.169 | 0.097 | 0.078 | 0.116 | 0.516 | 0.673 | False |
| 2 | L1 | km | aft | 0.240 | 0.227 | 0.250 | 0.308 | 0.289 | 0.329 | 0.516 | 0.756 | False |
| 2 | L1 | km | xgbse | 0.152 | 0.138 | 0.166 | 0.099 | 0.075 | 0.125 | 0.516 | 0.668 | False |
| 2 | L1 | cox | aft | 0.083 | 0.076 | 0.091 | 0.234 | 0.217 | 0.251 | 0.673 | 0.756 | False |
| 2 | L1 | cox | xgbse | -0.005 | -0.017 | 0.006 | 0.002 | -0.024 | 0.024 | 0.673 | 0.668 | False |
| 2 | L1 | aft | xgbse | -0.088 | -0.101 | -0.076 | -0.303 | -0.343 | -0.264 | 0.756 | 0.668 | False |
| 2 | L2 | km | cox | 0.158 | 0.149 | 0.168 | 0.083 | 0.063 | 0.103 | 0.514 | 0.672 | False |
| 2 | L2 | km | aft | 0.098 | 0.085 | 0.110 | -0.031 | -0.054 | -0.006 | 0.514 | 0.612 | False |
| 2 | L2 | km | xgbse | 0.197 | 0.188 | 0.208 | 0.126 | 0.101 | 0.149 | 0.514 | 0.711 | False |
| 2 | L2 | cox | aft | -0.060 | -0.066 | -0.054 | -0.124 | -0.129 | -0.120 | 0.672 | 0.612 | False |
| 2 | L2 | cox | xgbse | 0.039 | 0.031 | 0.049 | 0.047 | 0.023 | 0.069 | 0.672 | 0.711 | False |
| 2 | L2 | aft | xgbse | 0.100 | 0.087 | 0.112 | 0.152 | 0.129 | 0.172 | 0.612 | 0.711 | False |
| 3 | L0 | km | cox | 0.265 | 0.241 | 0.290 | 0.350 | 0.326 | 0.374 | 0.509 | 0.774 | False |
| 3 | L0 | km | aft | 0.294 | 0.270 | 0.313 | 0.433 | 0.406 | 0.465 | 0.509 | 0.803 | False |
| 3 | L0 | km | xgbse | 0.283 | 0.262 | 0.302 | 0.337 | 0.305 | 0.375 | 0.509 | 0.792 | False |
| 3 | L0 | cox | aft | 0.030 | 0.018 | 0.043 | 0.128 | 0.107 | 0.151 | 0.774 | 0.803 | False |
| 3 | L0 | cox | xgbse | 0.018 | 0.001 | 0.034 | -0.019 | -0.066 | 0.022 | 0.774 | 0.792 | False |
| 3 | L0 | aft | xgbse | -0.012 | -0.025 | 0.004 | -0.169 | -0.220 | -0.122 | 0.803 | 0.792 | False |
| 3 | L1 | km | cox | 0.225 | 0.185 | 0.257 | 0.268 | 0.239 | 0.298 | 0.518 | 0.743 | False |
| 3 | L1 | km | aft | 0.236 | 0.199 | 0.268 | 0.325 | 0.291 | 0.357 | 0.518 | 0.755 | False |
| 3 | L1 | km | xgbse | 0.225 | 0.194 | 0.257 | 0.295 | 0.248 | 0.339 | 0.518 | 0.743 | False |
| 3 | L1 | cox | aft | 0.012 | 0.005 | 0.020 | 0.078 | 0.058 | 0.098 | 0.743 | 0.755 | False |
| 3 | L1 | cox | xgbse | 0.000 | -0.029 | 0.029 | 0.037 | -0.026 | 0.090 | 0.743 | 0.743 | False |
| 3 | L1 | aft | xgbse | -0.011 | -0.039 | 0.016 | -0.044 | -0.115 | 0.011 | 0.755 | 0.743 | False |
| 3 | L2 | km | cox | 0.298 | 0.272 | 0.320 | 0.356 | 0.314 | 0.400 | 0.506 | 0.804 | False |
| 3 | L2 | km | aft | 0.297 | 0.273 | 0.320 | 0.334 | 0.291 | 0.377 | 0.506 | 0.804 | False |
| 3 | L2 | km | xgbse | 0.277 | 0.252 | 0.299 | 0.324 | 0.263 | 0.375 | 0.506 | 0.783 | False |
| 3 | L2 | cox | aft | -0.001 | -0.002 | 0.000 | -0.034 | -0.041 | -0.026 | 0.804 | 0.804 | False |
| 3 | L2 | cox | xgbse | -0.021 | -0.041 | -0.003 | -0.049 | -0.112 | 0.009 | 0.804 | 0.783 | False |
| 3 | L2 | aft | xgbse | -0.020 | -0.040 | -0.002 | -0.014 | -0.071 | 0.039 | 0.804 | 0.783 | False |

AFT family by AIC on each fold's train:

| fold | landmark | n_features | aft_family |
|---|---|---|---|
| 2 | L0 | 11 | loglogistic |
| 2 | L1 | 16 | loglogistic |
| 2 | L2 | 21 | weibull |
| 3 | L0 | 11 | loglogistic |
| 3 | L1 | 15 | loglogistic |
| 3 | L2 | 21 | weibull |

## Ablation (Cox without one feature group, folds; report only: C3, D8)

`c_loss` = C of the full Cox minus C without the group; `mae_loss` = relative MAE increase. Near 0 = the group adds little.

| fold | landmark | dropped | c_loss | mae_loss |
|---|---|---|---|---|
| 2 | L0 | vendor slow rate | -0.006 | -0.010 |
| 2 | L1 | price changes | -0.000 | 0.000 |
| 2 | L1 | vendor slow rate | -0.049 | -0.133 |
| 2 | L2 | IR weekday | 0.005 | 0.038 |
| 2 | L2 | price changes | -0.000 | -0.000 |
| 2 | L2 | vendor slow rate | -0.075 | -0.205 |
| 3 | L0 | vendor slow rate | 0.053 | 0.177 |
| 3 | L1 | price changes | -0.002 | -0.001 |
| 3 | L1 | vendor slow rate | 0.033 | 0.100 |
| 3 | L2 | IR weekday | -0.000 | -0.012 |
| 3 | L2 | price changes | -0.001 | 0.001 |
| 3 | L2 | vendor slow rate | 0.003 | -0.036 |

## Main test (reported once, after selection)

Train = 3-way items created before T, as of T. Test = POs created from T, followed to the log's end. Uno's C at tau = the longest of 30/60/90 days (at most 90) that every test category is followed and where the test's censoring survival is still >= 0.2 (E7: no IPCW weight above 5; at day 90 only a few hundred L1/L2 items are still followed); column `tau`. AUC and Brier at 30, 60, 90 days under the same rule; NaN = not scorable. `within_7_paid` = paid items (t <= 90) whose clipped median is within 7 days.

| landmark | model | selected | n_train | n_test | n_test_paid | tau | uno_c | mae_po | within_7_paid | auc_30 | auc_60 | auc_90 | brier_30 | brier_60 | brier_90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L0 | km | False | 189291 | 46698 | 13286 | 60.000 | 0.510 | 21.367 | 0.123 | 0.518 | 0.511 | nan | 0.040 | 0.186 | nan |
| L0 | cox | True | 189291 | 46698 | 13286 | 60.000 | 0.808 | 14.400 | 0.232 | 0.842 | 0.847 | nan | 0.038 | 0.142 | nan |
| L0 | aft | False | 189291 | 46698 | 13286 | 60.000 | 0.819 | 12.620 | 0.293 | 0.861 | 0.855 | nan | 0.034 | 0.131 | nan |
| L0 | xgbse | False | 189291 | 46698 | 13286 | 60.000 | 0.817 | 12.713 | 0.295 | 0.862 | 0.854 | nan | 0.036 | 0.138 | nan |
| L1 | km | False | 171611 | 40754 | 13217 | 60.000 | 0.517 | 22.712 | 0.171 | 0.521 | 0.524 | nan | 0.074 | 0.239 | nan |
| L1 | cox | False | 171611 | 40754 | 13217 | 60.000 | 0.776 | 16.107 | 0.280 | 0.828 | 0.827 | nan | 0.068 | 0.182 | nan |
| L1 | aft | True | 171611 | 40754 | 13217 | 60.000 | 0.780 | 15.388 | 0.350 | 0.838 | 0.829 | nan | 0.061 | 0.180 | nan |
| L1 | xgbse | False | 171611 | 40754 | 13217 | 60.000 | 0.785 | 14.951 | 0.333 | 0.829 | 0.840 | nan | 0.058 | 0.181 | nan |
| L2 | km | False | 158355 | 34987 | 13234 | 60.000 | 0.508 | 25.098 | 0.113 | 0.512 | 0.510 | nan | 0.206 | 0.250 | nan |
| L2 | cox | True | 158355 | 34987 | 13234 | 60.000 | 0.794 | 14.976 | 0.389 | 0.831 | 0.914 | nan | 0.153 | 0.128 | nan |
| L2 | aft | False | 158355 | 34987 | 13234 | 60.000 | 0.798 | 15.042 | 0.402 | 0.835 | 0.916 | nan | 0.149 | 0.134 | nan |
| L2 | xgbse | False | 158355 | 34987 | 13234 | 60.000 | 0.775 | 16.455 | 0.316 | 0.788 | 0.885 | nan | 0.184 | 0.131 | nan |

Gains over KM on the test (95% PO-bootstrap CI):

PO-bootstrap CIs treat POs as independent; items of one vendor are not, and whole-vendor CIs are 2-4 times wider (reports/vendor_baseline.md). Read narrow gains with that in mind.

| landmark | candidate | c_gain | c_gain_lo | c_gain_hi | mae_gain | mae_gain_lo | mae_gain_hi |
|---|---|---|---|---|---|---|---|
| L0 | cox | 0.298 | 0.282 | 0.313 | 0.326 | 0.310 | 0.344 |
| L0 | aft | 0.309 | 0.294 | 0.325 | 0.409 | 0.386 | 0.435 |
| L0 | xgbse | 0.307 | 0.293 | 0.324 | 0.405 | 0.380 | 0.432 |
| L1 | cox | 0.258 | 0.241 | 0.273 | 0.291 | 0.269 | 0.315 |
| L1 | aft | 0.262 | 0.244 | 0.276 | 0.322 | 0.292 | 0.354 |
| L1 | xgbse | 0.268 | 0.253 | 0.283 | 0.342 | 0.314 | 0.368 |
| L2 | cox | 0.287 | 0.273 | 0.302 | 0.403 | 0.373 | 0.426 |
| L2 | aft | 0.290 | 0.277 | 0.305 | 0.401 | 0.374 | 0.423 |
| L2 | xgbse | 0.267 | 0.252 | 0.283 | 0.344 | 0.310 | 0.377 |

## Largest Cox terms on the test fit (top 12 by |coef|)

Fine-Gray coefficients: positive = paid sooner. For prediction only; not causal (B3).

| landmark | term | coef |
|---|---|---|
| L0 | vendor_slow_rate | -2.038 |
| L0 | spend_area=Logistics | -1.149 |
| L0 | spend_area=CAPEX & SOCS | 0.730 |
| L0 | spend_area=Sales | 0.723 |
| L0 | spend_area=Others | 0.423 |
| L0 | spend_area=Trading & End Products | 0.165 |
| L0 | has_requisition | -0.154 |
| L0 | log_po_items | -0.147 |
| L0 | spend_area=Latex & Monomers | 0.135 |
| L0 | log_value | -0.032 |
| L0 | spend_area=Pigments & Colorants | 0.014 |
| L0 | spend_area=Additives | 0.011 |
| L1 | vendor_slow_rate | -1.910 |
| L1 | spend_area=Logistics | -0.940 |
| L1 | spend_area=CAPEX & SOCS | 0.858 |
| L1 | spend_area=Sales | 0.713 |
| L1 | has_ses | -0.621 |
| L1 | spend_area=Others | 0.589 |
| L1 | spend_area=Trading & End Products | 0.486 |
| L1 | spend_area=Pigments & Colorants | 0.257 |
| L1 | order_confirmed | -0.193 |
| L1 | log_price_changes | -0.192 |
| L1 | log_quantity_changes | -0.136 |
| L1 | log_po_items | -0.104 |
| L2 | vendor_slow_rate | -1.844 |
| L2 | spend_area=CAPEX & SOCS | 1.532 |
| L2 | spend_area=Sales | 1.082 |
| L2 | spend_area=Trading & End Products | 0.909 |
| L2 | spend_area=Others | 0.808 |
| L2 | spend_area=Pigments & Colorants | 0.565 |
| L2 | ir_before_gr | -0.458 |
| L2 | order_confirmed | -0.318 |
| L2 | ir_weekday=5 | -0.313 |
| L2 | approval_changed | -0.300 |
| L2 | has_ses | 0.232 |
| L2 | spend_area=Additives | 0.202 |
