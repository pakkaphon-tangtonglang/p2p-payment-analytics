# Alarms: is a model alarm worth it on top of the worklist rules?

Cost model (decision log D4-D7, Fahrenkrog-Petersen et al. 2022): an intervention costs 10 staff minutes and prevents a slow outcome with probability 0.5; a slow item nobody chased costs 30 minutes; a false alarm costs 0 extra. Money: EUR 0.45 and THB 3 per minute (D4). One alarm per item per landmark.

"Slow" = unpaid and not deleted on the category's P75 day (B4); P75 relearned on each fold's train. Items deleted before P75 have no label and are left out. Rules = worklist rule a or b (D1) first fired in a daily snapshot before the P75 day (rule d fires after P90, too late to prevent anything).

Models: the C6 selection (L0: cox, L1: aft, L2: cox) and Kaplan-Meier for reference. Threshold tuned on fold 2 (items whose P75 day falls before T), result on fold 3 (report only, B4; the C6 model selection also looked at fold 3, so these results may be slightly optimistic). The cost formula gives q* = 0.67 if the probabilities are calibrated.

## Tuned thresholds (fold 2)

| landmark | model | tuned_threshold | n_tune | tune_slow_share |
|---|---|---|---|---|
| L0 | cox | 1.000 | 20035 | 0.229 |
| L0 | km | 1.000 | 20035 | 0.229 |
| L1 | aft | 0.560 | 19792 | 0.220 |
| L1 | km | 0.500 | 19792 | 0.220 |
| L2 | cox | 0.910 | 18914 | 0.184 |
| L2 | km | 0.910 | 18914 | 0.184 |

## Policies on fold 3

| landmark | model | threshold_kind | threshold | policy | n_items | n_slow | n_interventions | minutes | minutes_saved_vs_none | eur | thb | precision | recall | alarms_per_day |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L0 | cox | tuned on fold 2 | 1.000 | none | 36520 | 11358 | 0 | 340740.000 | 0.000 | 153333.000 | 1022220.000 | nan | 0.000 | 0.000 |
| L0 | cox | tuned on fold 2 | 1.000 | rules only | 36520 | 11358 | 522 | 343860.000 | -3120.000 | 154737.000 | 1031580.000 | 0.268 | 0.012 | 0.000 |
| L0 | cox | tuned on fold 2 | 1.000 | model only | 36520 | 11358 | 0 | 340740.000 | 0.000 | 153333.000 | 1022220.000 | nan | 0.000 | 0.000 |
| L0 | cox | tuned on fold 2 | 1.000 | model + rules | 36520 | 11358 | 522 | 343860.000 | -3120.000 | 154737.000 | 1031580.000 | 0.268 | 0.012 | 0.000 |
| L0 | cox | cost formula q* | 0.667 | none | 36520 | 11358 | 0 | 340740.000 | 0.000 | 153333.000 | 1022220.000 | nan | 0.000 | 0.000 |
| L0 | cox | cost formula q* | 0.667 | rules only | 36520 | 11358 | 522 | 343860.000 | -3120.000 | 154737.000 | 1031580.000 | 0.268 | 0.012 | 0.000 |
| L0 | cox | cost formula q* | 0.667 | model only | 36520 | 11358 | 7292 | 323975.000 | 16765.000 | 145788.750 | 971925.000 | 0.820 | 0.526 | 114.344 |
| L0 | cox | cost formula q* | 0.667 | model + rules | 36520 | 11358 | 7721 | 327500.000 | 13240.000 | 147375.000 | 982500.000 | 0.781 | 0.531 | 114.344 |
| L0 | km | tuned on fold 2 | 1.000 | none | 36520 | 11358 | 0 | 340740.000 | 0.000 | 153333.000 | 1022220.000 | nan | 0.000 | 0.000 |
| L0 | km | tuned on fold 2 | 1.000 | rules only | 36520 | 11358 | 522 | 343860.000 | -3120.000 | 154737.000 | 1031580.000 | 0.268 | 0.012 | 0.000 |
| L0 | km | tuned on fold 2 | 1.000 | model only | 36520 | 11358 | 0 | 340740.000 | 0.000 | 153333.000 | 1022220.000 | nan | 0.000 | 0.000 |
| L0 | km | tuned on fold 2 | 1.000 | model + rules | 36520 | 11358 | 522 | 343860.000 | -3120.000 | 154737.000 | 1031580.000 | 0.268 | 0.012 | 0.000 |
| L0 | km | cost formula q* | 0.667 | none | 36520 | 11358 | 0 | 340740.000 | 0.000 | 153333.000 | 1022220.000 | nan | 0.000 | 0.000 |
| L0 | km | cost formula q* | 0.667 | rules only | 36520 | 11358 | 522 | 343860.000 | -3120.000 | 154737.000 | 1031580.000 | 0.268 | 0.012 | 0.000 |
| L0 | km | cost formula q* | 0.667 | model only | 36520 | 11358 | 0 | 340740.000 | 0.000 | 153333.000 | 1022220.000 | nan | 0.000 | 0.000 |
| L0 | km | cost formula q* | 0.667 | model + rules | 36520 | 11358 | 522 | 343860.000 | -3120.000 | 154737.000 | 1031580.000 | 0.268 | 0.012 | 0.000 |
| L1 | aft | tuned on fold 2 | 0.560 | none | 35208 | 10132 | 0 | 303960.000 | 0.000 | 136782.000 | 911880.000 | nan | 0.000 | 0.000 |
| L1 | aft | tuned on fold 2 | 0.560 | rules only | 35208 | 10132 | 495 | 307050.000 | -3090.000 | 138172.500 | 921150.000 | 0.251 | 0.012 | 0.000 |
| L1 | aft | tuned on fold 2 | 0.560 | model only | 35208 | 10132 | 7120 | 285205.000 | 18755.000 | 128342.250 | 855615.000 | 0.842 | 0.592 | 42.759 |
| L1 | aft | tuned on fold 2 | 0.560 | model + rules | 35208 | 10132 | 7513 | 288595.000 | 15365.000 | 129867.750 | 865785.000 | 0.803 | 0.595 | 42.759 |
| L1 | aft | cost formula q* | 0.667 | none | 35208 | 10132 | 0 | 303960.000 | 0.000 | 136782.000 | 911880.000 | nan | 0.000 | 0.000 |
| L1 | aft | cost formula q* | 0.667 | rules only | 35208 | 10132 | 495 | 307050.000 | -3090.000 | 138172.500 | 921150.000 | 0.251 | 0.012 | 0.000 |
| L1 | aft | cost formula q* | 0.667 | model only | 35208 | 10132 | 4984 | 286765.000 | 17195.000 | 129044.250 | 860295.000 | 0.897 | 0.441 | 29.931 |
| L1 | aft | cost formula q* | 0.667 | model + rules | 35208 | 10132 | 5382 | 290160.000 | 13800.000 | 130572.000 | 870480.000 | 0.838 | 0.445 | 29.931 |
| L1 | km | tuned on fold 2 | 0.500 | none | 35208 | 10132 | 0 | 303960.000 | 0.000 | 136782.000 | 911880.000 | nan | 0.000 | 0.000 |
| L1 | km | tuned on fold 2 | 0.500 | rules only | 35208 | 10132 | 495 | 307050.000 | -3090.000 | 138172.500 | 921150.000 | 0.251 | 0.012 | 0.000 |
| L1 | km | tuned on fold 2 | 0.500 | model only | 35208 | 10132 | 1706 | 298655.000 | 5305.000 | 134394.750 | 895965.000 | 0.874 | 0.147 | 10.245 |
| L1 | km | tuned on fold 2 | 0.500 | model + rules | 35208 | 10132 | 2161 | 301465.000 | 2495.000 | 135659.250 | 904395.000 | 0.744 | 0.159 | 10.245 |
| L1 | km | cost formula q* | 0.667 | none | 35208 | 10132 | 0 | 303960.000 | 0.000 | 136782.000 | 911880.000 | nan | 0.000 | 0.000 |
| L1 | km | cost formula q* | 0.667 | rules only | 35208 | 10132 | 495 | 307050.000 | -3090.000 | 138172.500 | 921150.000 | 0.251 | 0.012 | 0.000 |
| L1 | km | cost formula q* | 0.667 | model only | 35208 | 10132 | 895 | 300325.000 | 3635.000 | 135146.250 | 900975.000 | 0.937 | 0.083 | 5.375 |
| L1 | km | cost formula q* | 0.667 | model + rules | 35208 | 10132 | 1373 | 303305.000 | 655.000 | 136487.250 | 909915.000 | 0.698 | 0.095 | 5.375 |
| L2 | cox | tuned on fold 2 | 0.910 | none | 33132 | 8048 | 0 | 241440.000 | 0.000 | 108648.000 | 724320.000 | nan | 0.000 | 0.000 |
| L2 | cox | tuned on fold 2 | 0.910 | rules only | 33132 | 8048 | 522 | 244560.000 | -3120.000 | 110052.000 | 733680.000 | 0.268 | 0.017 | 0.000 |
| L2 | cox | tuned on fold 2 | 0.910 | model only | 33132 | 8048 | 1208 | 237260.000 | 4180.000 | 106767.000 | 711780.000 | 0.897 | 0.135 | 7.086 |
| L2 | cox | tuned on fold 2 | 0.910 | model + rules | 33132 | 8048 | 1725 | 240405.000 | 1035.000 | 108182.250 | 721215.000 | 0.707 | 0.151 | 7.086 |
| L2 | cox | cost formula q* | 0.667 | none | 33132 | 8048 | 0 | 241440.000 | 0.000 | 108648.000 | 724320.000 | nan | 0.000 | 0.000 |
| L2 | cox | cost formula q* | 0.667 | rules only | 33132 | 8048 | 522 | 244560.000 | -3120.000 | 110052.000 | 733680.000 | 0.268 | 0.017 | 0.000 |
| L2 | cox | cost formula q* | 0.667 | model only | 33132 | 8048 | 4242 | 229695.000 | 11745.000 | 103362.750 | 689085.000 | 0.851 | 0.449 | 24.883 |
| L2 | cox | cost formula q* | 0.667 | model + rules | 33132 | 8048 | 4670 | 233240.000 | 8200.000 | 104958.000 | 699720.000 | 0.784 | 0.455 | 24.883 |
| L2 | km | tuned on fold 2 | 0.910 | none | 33132 | 8048 | 0 | 241440.000 | 0.000 | 108648.000 | 724320.000 | nan | 0.000 | 0.000 |
| L2 | km | tuned on fold 2 | 0.910 | rules only | 33132 | 8048 | 522 | 244560.000 | -3120.000 | 110052.000 | 733680.000 | 0.268 | 0.017 | 0.000 |
| L2 | km | tuned on fold 2 | 0.910 | model only | 33132 | 8048 | 562 | 239860.000 | 1580.000 | 107937.000 | 719580.000 | 0.854 | 0.060 | 3.297 |
| L2 | km | tuned on fold 2 | 0.910 | model + rules | 33132 | 8048 | 1084 | 242980.000 | -1540.000 | 109341.000 | 728940.000 | 0.572 | 0.077 | 3.297 |
| L2 | km | cost formula q* | 0.667 | none | 33132 | 8048 | 0 | 241440.000 | 0.000 | 108648.000 | 724320.000 | nan | 0.000 | 0.000 |
| L2 | km | cost formula q* | 0.667 | rules only | 33132 | 8048 | 522 | 244560.000 | -3120.000 | 110052.000 | 733680.000 | 0.268 | 0.017 | 0.000 |
| L2 | km | cost formula q* | 0.667 | model only | 33132 | 8048 | 1359 | 240225.000 | 1215.000 | 108101.250 | 720675.000 | 0.726 | 0.123 | 7.972 |
| L2 | km | cost formula q* | 0.667 | model + rules | 33132 | 8048 | 1880 | 243350.000 | -1910.000 | 109507.500 | 730050.000 | 0.599 | 0.140 | 7.972 |

## Does the model add value over the rules? (D7 check)

- L0: sign flips: the model pays only at ratio/effectiveness 2x/0.75, 3x/0.5, 3x/0.75, 4x/0.5, 4x/0.75, 5x/0.25, 5x/0.5, 5x/0.75, 6x/0.25, 6x/0.5, 6x/0.75
- L1: sign flips: the model pays only at ratio/effectiveness 2x/0.75, 3x/0.5, 3x/0.75, 4x/0.5, 4x/0.75, 5x/0.25, 5x/0.5, 5x/0.75, 6x/0.25, 6x/0.5, 6x/0.75
- L2: sign flips: the model pays only at ratio/effectiveness 2x/0.75, 3x/0.5, 3x/0.75, 4x/0.5, 4x/0.75, 5x/0.25, 5x/0.5, 5x/0.75, 6x/0.25, 6x/0.5, 6x/0.75

Minutes saved by "model + rules" over "rules only" on fold 3 (selected model, 10-minute check, no compensation, threshold = q* of each cell). Rows = slow cost / check cost:

| landmark | ratio | eff 0.25 | eff 0.5 | eff 0.75 |
|---|---|---|---|---|
| L0 | 1.000 | 0.000 | 0.000 | 0.000 |
| L0 | 2.000 | 0.000 | 0.000 | 16360.000 |
| L0 | 3.000 | 0.000 | 16360.000 | 75910.000 |
| L0 | 4.000 | 0.000 | 55330.000 | 140900.000 |
| L0 | 5.000 | 5442.500 | 97225.000 | 206132.500 |
| L0 | 6.000 | 16360.000 | 140900.000 | 270355.000 |
| L0 | 10.000 | 97225.000 | 313440.000 | 542755.000 |
| L0 | 20.000 | 313440.000 | 792440.000 | 1321080.000 |
| L1 | 1.000 | 0.000 | 0.000 | 0.000 |
| L1 | 2.000 | 0.000 | 0.000 | 16890.000 |
| L1 | 3.000 | 0.000 | 16890.000 | 71065.000 |
| L1 | 4.000 | 0.000 | 51490.000 | 130840.000 |
| L1 | 5.000 | 8072.500 | 90340.000 | 192355.000 |
| L1 | 6.000 | 16890.000 | 130840.000 | 253940.000 |
| L1 | 10.000 | 90340.000 | 293630.000 | 493050.000 |
| L1 | 20.000 | 293630.000 | 712990.000 | 1187750.000 |
| L2 | 1.000 | 0.000 | 0.000 | 0.000 |
| L2 | 2.000 | 0.000 | 0.000 | 11320.000 |
| L2 | 3.000 | 0.000 | 11320.000 | 48660.000 |
| L2 | 4.000 | 0.000 | 33700.000 | 98970.000 |
| L2 | 5.000 | 3765.000 | 63575.000 | 149197.500 |
| L2 | 6.000 | 11320.000 | 98970.000 | 199985.000 |
| L2 | 10.000 | 63575.000 | 233380.000 | 407275.000 |
| L2 | 20.000 | 233380.000 | 585380.000 | 955430.000 |

## Break-even (D6)

Smallest slow-cost / check-cost ratio from which "model + rules" beats "rules only" (effectiveness 0.5). In words: the model pays if one slow item costs at least this many times one check.

| landmark | model | breakeven_ratio |
|---|---|---|
| L0 | cox | 2.250 |
| L0 | km | 7.250 |
| L1 | aft | 2.250 |
| L1 | km | 2.250 |
| L2 | cox | 2.500 |
| L2 | km | 2.750 |

## Calibration on fold 3 (mean P(slow) vs observed slow share)

| landmark | model | group | n | mean_p_slow | slow_share |
|---|---|---|---|---|---|
| L0 | cox | all | 36520 | 0.289 | 0.311 |
| L0 | cox | fifth 1 | 7304 | 0.009 | 0.040 |
| L0 | cox | fifth 2 | 7304 | 0.056 | 0.114 |
| L0 | cox | fifth 3 | 7304 | 0.139 | 0.132 |
| L0 | cox | fifth 4 | 7304 | 0.416 | 0.450 |
| L0 | cox | fifth 5 | 7304 | 0.829 | 0.819 |
| L0 | km | all | 36520 | 0.276 | 0.311 |
| L0 | km | fifth 1 | 36520 | 0.276 | 0.311 |
| L1 | aft | all | 35208 | 0.281 | 0.288 |
| L1 | aft | fifth 1 | 7042 | 0.026 | 0.033 |
| L1 | aft | fifth 2 | 7041 | 0.061 | 0.081 |
| L1 | aft | fifth 3 | 7045 | 0.149 | 0.082 |
| L1 | aft | fifth 4 | 7038 | 0.372 | 0.400 |
| L1 | aft | fifth 5 | 7042 | 0.796 | 0.844 |
| L1 | km | all | 35208 | 0.209 | 0.288 |
| L1 | km | fifth 1 | 7055 | 0.108 | 0.108 |
| L1 | km | fifth 2 | 7553 | 0.139 | 0.148 |
| L1 | km | fifth 3 | 6530 | 0.170 | 0.239 |
| L1 | km | fifth 4 | 7030 | 0.217 | 0.461 |
| L1 | km | fifth 5 | 7040 | 0.411 | 0.491 |
| L2 | cox | all | 33132 | 0.238 | 0.243 |
| L2 | cox | fifth 1 | 6627 | 0.000 | 0.010 |
| L2 | cox | fifth 2 | 6626 | 0.009 | 0.036 |
| L2 | cox | fifth 3 | 6627 | 0.080 | 0.065 |
| L2 | cox | fifth 4 | 6625 | 0.334 | 0.348 |
| L2 | cox | fifth 5 | 6627 | 0.765 | 0.756 |
| L2 | km | all | 33132 | 0.223 | 0.243 |
| L2 | km | fifth 1 | 6694 | 0.067 | 0.105 |
| L2 | km | fifth 2 | 6569 | 0.129 | 0.357 |
| L2 | km | fifth 3 | 6775 | 0.174 | 0.238 |
| L2 | km | fifth 4 | 6470 | 0.240 | 0.135 |
| L2 | km | fifth 5 | 6624 | 0.505 | 0.379 |

Full sensitivity grid (check minutes 5/10/20, compensation 0 or half a check): reports/alarms_sensitivity.parquet.
