# Alarms when slowness is the vendor's contract terms (E5)

Fold-3 alarm sets, selected models and fold-2 tuned thresholds as in `alarms.md`; D5-D7 base costs (alarm 10 min, slow item 30 min, a check fixes half). A vendor is **usually slow** when its smoothed slow rate from labels known before the item's Create is at least 0.5 (sensitivity: 0.3, 0.5, 0.7). E5 counts a slow item as fixable only when its vendor is not usually slow: paying before terms is not an AP goal, so a check cannot help there.

## Where the slow items are

| landmark | usually_slow_cutoff | n_items | n_slow | share_items_usually_slow_vendor | share_slow_from_usually_slow_vendor | slow_rate_usually_slow_vendors | slow_rate_other_vendors |
|---|---|---|---|---|---|---|---|
| L0 | 0.300 | 36520 | 11358 | 0.313 | 0.752 | 0.746 | 0.112 |
| L0 | 0.500 | 36520 | 11358 | 0.212 | 0.552 | 0.809 | 0.177 |
| L0 | 0.700 | 36520 | 11358 | 0.120 | 0.345 | 0.896 | 0.231 |
| L1 | 0.300 | 35208 | 10132 | 0.308 | 0.784 | 0.733 | 0.090 |
| L1 | 0.500 | 35208 | 10132 | 0.204 | 0.563 | 0.794 | 0.158 |
| L1 | 0.700 | 35208 | 10132 | 0.116 | 0.357 | 0.888 | 0.209 |
| L2 | 0.300 | 33132 | 8048 | 0.284 | 0.810 | 0.692 | 0.064 |
| L2 | 0.500 | 33132 | 8048 | 0.182 | 0.566 | 0.755 | 0.129 |
| L2 | 0.700 | 33132 | 8048 | 0.093 | 0.325 | 0.851 | 0.181 |

## Minutes saved over no alarms (cutoff 0.5)

| landmark | model | threshold | slow_counted | policy | n_interventions | share_to_usually_slow | minutes_saved_vs_none |
|---|---|---|---|---|---|---|---|
| L0 | cox | 1.000 | every slow item (B4) | rules only | 522 | 0.190 | -3120.000 |
| L0 | cox | 1.000 | every slow item (B4) | model + rules | 522 | 0.190 | -3120.000 |
| L0 | cox | 1.000 | every slow item (B4) | model + rules, skip usually-slow vendors | 423 | 0.000 | -3450.000 |
| L0 | cox | 1.000 | slow, vendor not usually slow (E5) | rules only | 522 | 0.190 | -4440.000 |
| L0 | cox | 1.000 | slow, vendor not usually slow (E5) | model + rules | 522 | 0.190 | -4440.000 |
| L0 | cox | 1.000 | slow, vendor not usually slow (E5) | model + rules, skip usually-slow vendors | 423 | 0.000 | -3450.000 |
| L1 | aft | 0.560 | every slow item (B4) | rules only | 495 | 0.192 | -3090.000 |
| L1 | aft | 0.560 | every slow item (B4) | model + rules | 7513 | 0.792 | 15365.000 |
| L1 | aft | 0.560 | every slow item (B4) | model + rules, skip usually-slow vendors | 1560 | 0.000 | -1635.000 |
| L1 | aft | 0.560 | slow, vendor not usually slow (E5) | rules only | 495 | 0.192 | -4350.000 |
| L1 | aft | 0.560 | slow, vendor not usually slow (E5) | model + rules | 7513 | 0.792 | -61165.000 |
| L1 | aft | 0.560 | slow, vendor not usually slow (E5) | model + rules, skip usually-slow vendors | 1560 | 0.000 | -1635.000 |
| L2 | cox | 0.910 | every slow item (B4) | rules only | 522 | 0.190 | -3120.000 |
| L2 | cox | 0.910 | every slow item (B4) | model + rules | 1725 | 0.630 | 1035.000 |
| L2 | cox | 0.910 | every slow item (B4) | model + rules, skip usually-slow vendors | 639 | 0.000 | -3105.000 |
| L2 | cox | 0.910 | slow, vendor not usually slow (E5) | rules only | 522 | 0.190 | -4440.000 |
| L2 | cox | 0.910 | slow, vendor not usually slow (E5) | model + rules | 1725 | 0.630 | -13965.000 |
| L2 | cox | 0.910 | slow, vendor not usually slow (E5) | model + rules, skip usually-slow vendors | 639 | 0.000 | -3105.000 |

## Vendors that get the most alarms (model + rules; top 5)

| landmark | vendor | share_of_alarms | vendor_slow_rate_mean |
|---|---|---|---|
| L0 | vendorID_0108 | 0.320 | 0.015 |
| L0 | vendorID_0136 | 0.155 | 0.955 |
| L0 | vendorID_0104 | 0.054 | 0.025 |
| L0 | vendorID_0239 | 0.029 | 0.046 |
| L0 | vendorID_0003 | 0.021 | 0.045 |
| L1 | vendorID_0136 | 0.281 | 0.957 |
| L1 | vendorID_0120 | 0.198 | 0.566 |
| L1 | vendorID_0197 | 0.081 | 0.975 |
| L1 | vendorID_0182 | 0.045 | 0.462 |
| L1 | vendorID_0096 | 0.031 | 0.927 |
| L2 | vendorID_0136 | 0.150 | 0.954 |
| L2 | vendorID_0197 | 0.147 | 0.976 |
| L2 | vendorID_0108 | 0.098 | 0.015 |
| L2 | vendorID_0096 | 0.084 | 0.927 |
| L2 | vendorID_0167 | 0.038 | 0.608 |

## Sensitivity to the cutoff

| landmark | usually_slow_cutoff | slow_counted | policy | minutes_saved_vs_none |
|---|---|---|---|---|
| L0 | 0.300 | every slow item (B4) | model + rules | -3120.000 |
| L0 | 0.300 | every slow item (B4) | model + rules, skip usually-slow vendors | -3480.000 |
| L0 | 0.300 | slow, vendor not usually slow (E5) | model + rules | -4800.000 |
| L0 | 0.300 | slow, vendor not usually slow (E5) | model + rules, skip usually-slow vendors | -3480.000 |
| L0 | 0.500 | every slow item (B4) | model + rules | -3120.000 |
| L0 | 0.500 | every slow item (B4) | model + rules, skip usually-slow vendors | -3450.000 |
| L0 | 0.500 | slow, vendor not usually slow (E5) | model + rules | -4440.000 |
| L0 | 0.500 | slow, vendor not usually slow (E5) | model + rules, skip usually-slow vendors | -3450.000 |
| L0 | 0.700 | every slow item (B4) | model + rules | -3120.000 |
| L0 | 0.700 | every slow item (B4) | model + rules, skip usually-slow vendors | -3515.000 |
| L0 | 0.700 | slow, vendor not usually slow (E5) | model + rules | -4335.000 |
| L0 | 0.700 | slow, vendor not usually slow (E5) | model + rules, skip usually-slow vendors | -3515.000 |
| L1 | 0.300 | every slow item (B4) | model + rules | 15365.000 |
| L1 | 0.300 | every slow item (B4) | model + rules, skip usually-slow vendors | -2665.000 |
| L1 | 0.300 | slow, vendor not usually slow (E5) | model + rules | -70675.000 |
| L1 | 0.300 | slow, vendor not usually slow (E5) | model + rules, skip usually-slow vendors | -2665.000 |
| L1 | 0.500 | every slow item (B4) | model + rules | 15365.000 |
| L1 | 0.500 | every slow item (B4) | model + rules, skip usually-slow vendors | -1635.000 |
| L1 | 0.500 | slow, vendor not usually slow (E5) | model + rules | -61165.000 |
| L1 | 0.500 | slow, vendor not usually slow (E5) | model + rules, skip usually-slow vendors | -1635.000 |
| L1 | 0.700 | every slow item (B4) | model + rules | 15365.000 |
| L1 | 0.700 | every slow item (B4) | model + rules, skip usually-slow vendors | 770.000 |
| L1 | 0.700 | slow, vendor not usually slow (E5) | model + rules | -36310.000 |
| L1 | 0.700 | slow, vendor not usually slow (E5) | model + rules, skip usually-slow vendors | 770.000 |
| L2 | 0.300 | every slow item (B4) | model + rules | 1035.000 |
| L2 | 0.300 | every slow item (B4) | model + rules, skip usually-slow vendors | -3235.000 |
| L2 | 0.300 | slow, vendor not usually slow (E5) | model + rules | -15315.000 |
| L2 | 0.300 | slow, vendor not usually slow (E5) | model + rules, skip usually-slow vendors | -3235.000 |
| L2 | 0.500 | every slow item (B4) | model + rules | 1035.000 |
| L2 | 0.500 | every slow item (B4) | model + rules, skip usually-slow vendors | -3105.000 |
| L2 | 0.500 | slow, vendor not usually slow (E5) | model + rules | -13965.000 |
| L2 | 0.500 | slow, vendor not usually slow (E5) | model + rules, skip usually-slow vendors | -3105.000 |
| L2 | 0.700 | every slow item (B4) | model + rules | 1035.000 |
| L2 | 0.700 | every slow item (B4) | model + rules, skip usually-slow vendors | -2415.000 |
| L2 | 0.700 | slow, vendor not usually slow (E5) | model + rules | -11205.000 |
| L2 | 0.700 | slow, vendor not usually slow (E5) | model + rules, skip usually-slow vendors | -2415.000 |
