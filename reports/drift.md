# Does retraining help? (drift, data before T only)

Models: the C6 selection (L0: cox, L1: aft, L2: cox). Cohorts = 3-way items whose PO was created in one month from 2018-04 to 2018-09, followed to T (2018-10-11). `fixed` = trained once on items created before 2018-04-01; `monthly` = retrained at each cohort's start on all history or on the last 3 months. Uno's C at tau = 30 days; gain over `fixed` with a paired PO-bootstrap 95% CI. The test after T is not used, so the answer can still decide how the final model is retrained.

## Summary (CI of the gain over `fixed` above 0 = better, below 0 = worse)

- L0, monthly, all history: better in 0, worse in 2, unclear in 4 of 6 cohorts
- L0, monthly, last 3 months: better in 3, worse in 1, unclear in 2 of 6 cohorts
- L1, monthly, all history: better in 3, worse in 0, unclear in 3 of 6 cohorts
- L1, monthly, last 3 months: better in 2, worse in 1, unclear in 3 of 6 cohorts
- L2, monthly, all history: better in 1, worse in 1, unclear in 4 of 6 cohorts
- L2, monthly, last 3 months: better in 2, worse in 1, unclear in 3 of 6 cohorts

## Uno's C per cohort

| landmark | cohort | fixed | monthly, all history | monthly, last 3 months |
|---|---|---|---|---|
| L0 | 2018-04 | 0.822 | 0.822 | 0.822 |
| L0 | 2018-05 | 0.806 | 0.795 | 0.796 |
| L0 | 2018-06 | 0.801 | 0.817 | 0.835 |
| L0 | 2018-07 | 0.831 | 0.832 | 0.859 |
| L0 | 2018-08 | 0.849 | 0.845 | 0.867 |
| L0 | 2018-09 | 0.842 | 0.818 | 0.848 |
| L1 | 2018-04 | 0.735 | 0.735 | 0.735 |
| L1 | 2018-05 | 0.769 | 0.792 | 0.747 |
| L1 | 2018-06 | 0.716 | 0.781 | 0.788 |
| L1 | 2018-07 | 0.774 | 0.816 | 0.814 |
| L1 | 2018-08 | 0.800 | 0.820 | 0.814 |
| L1 | 2018-09 | 0.777 | 0.805 | 0.801 |
| L2 | 2018-04 | 0.707 | 0.707 | 0.707 |
| L2 | 2018-05 | 0.722 | 0.689 | 0.690 |
| L2 | 2018-06 | 0.742 | 0.746 | 0.752 |
| L2 | 2018-07 | 0.742 | 0.762 | 0.769 |
| L2 | 2018-08 | 0.781 | 0.796 | 0.810 |
| L2 | 2018-09 | 0.825 | 0.822 | 0.798 |

## Gains with CIs

| landmark | model | cohort | strategy | n_train | n_cohort | c_index | c_gain_vs_fixed | c_gain_lo | c_gain_hi |
|---|---|---|---|---|---|---|---|---|---|
| L0 | cox | 2018-04 | fixed | 62813 | 20981 | 0.822 | 0.000 | 0.000 | 0.000 |
| L0 | cox | 2018-04 | monthly, all history | 62813 | 20981 | 0.822 | 0.000 | 0.000 | 0.000 |
| L0 | cox | 2018-04 | monthly, last 3 months | 62813 | 20981 | 0.822 | 0.000 | 0.000 | 0.000 |
| L0 | cox | 2018-05 | fixed | 62813 | 21479 | 0.806 | 0.000 | 0.000 | 0.000 |
| L0 | cox | 2018-05 | monthly, all history | 83774 | 21479 | 0.795 | -0.011 | -0.016 | -0.005 |
| L0 | cox | 2018-05 | monthly, last 3 months | 63746 | 21479 | 0.796 | -0.010 | -0.016 | -0.005 |
| L0 | cox | 2018-06 | fixed | 62813 | 21141 | 0.801 | 0.000 | 0.000 | 0.000 |
| L0 | cox | 2018-06 | monthly, all history | 105265 | 21141 | 0.817 | 0.016 | -0.001 | 0.039 |
| L0 | cox | 2018-06 | monthly, last 3 months | 65518 | 21141 | 0.835 | 0.034 | 0.020 | 0.055 |
| L0 | cox | 2018-07 | fixed | 62813 | 19887 | 0.831 | 0.000 | 0.000 | 0.000 |
| L0 | cox | 2018-07 | monthly, all history | 126440 | 19887 | 0.832 | 0.001 | -0.019 | 0.020 |
| L0 | cox | 2018-07 | monthly, last 3 months | 63420 | 19887 | 0.859 | 0.028 | 0.012 | 0.042 |
| L0 | cox | 2018-08 | fixed | 62813 | 18989 | 0.849 | 0.000 | 0.000 | 0.000 |
| L0 | cox | 2018-08 | monthly, all history | 146326 | 18989 | 0.845 | -0.003 | -0.016 | 0.011 |
| L0 | cox | 2018-08 | monthly, last 3 months | 62316 | 18989 | 0.867 | 0.018 | 0.001 | 0.036 |
| L0 | cox | 2018-09 | fixed | 62813 | 16789 | 0.842 | 0.000 | 0.000 | 0.000 |
| L0 | cox | 2018-09 | monthly, all history | 165389 | 16789 | 0.818 | -0.023 | -0.041 | -0.004 |
| L0 | cox | 2018-09 | monthly, last 3 months | 59887 | 16789 | 0.848 | 0.006 | -0.028 | 0.046 |
| L1 | aft | 2018-04 | fixed | 49005 | 19961 | 0.735 | 0.000 | 0.000 | 0.000 |
| L1 | aft | 2018-04 | monthly, all history | 49005 | 19961 | 0.735 | 0.000 | 0.000 | 0.000 |
| L1 | aft | 2018-04 | monthly, last 3 months | 49005 | 19961 | 0.735 | 0.000 | 0.000 | 0.000 |
| L1 | aft | 2018-05 | fixed | 49005 | 20580 | 0.769 | 0.000 | 0.000 | 0.000 |
| L1 | aft | 2018-05 | monthly, all history | 68793 | 20580 | 0.792 | 0.023 | 0.001 | 0.041 |
| L1 | aft | 2018-05 | monthly, last 3 months | 49926 | 20580 | 0.747 | -0.022 | -0.038 | -0.002 |
| L1 | aft | 2018-06 | fixed | 49005 | 20267 | 0.716 | 0.000 | 0.000 | 0.000 |
| L1 | aft | 2018-06 | monthly, all history | 89738 | 20267 | 0.781 | 0.065 | 0.045 | 0.084 |
| L1 | aft | 2018-06 | monthly, last 3 months | 51907 | 20267 | 0.788 | 0.072 | 0.053 | 0.093 |
| L1 | aft | 2018-07 | fixed | 49005 | 18657 | 0.774 | 0.000 | 0.000 | 0.000 |
| L1 | aft | 2018-07 | monthly, all history | 110524 | 18657 | 0.816 | 0.042 | 0.024 | 0.061 |
| L1 | aft | 2018-07 | monthly, last 3 months | 51163 | 18657 | 0.814 | 0.041 | 0.023 | 0.056 |
| L1 | aft | 2018-08 | fixed | 49005 | 17167 | 0.800 | 0.000 | 0.000 | 0.000 |
| L1 | aft | 2018-08 | monthly, all history | 130382 | 17167 | 0.820 | 0.020 | -0.004 | 0.043 |
| L1 | aft | 2018-08 | monthly, last 3 months | 51215 | 17167 | 0.814 | 0.014 | -0.017 | 0.043 |
| L1 | aft | 2018-09 | fixed | 49005 | 13035 | 0.777 | 0.000 | 0.000 | 0.000 |
| L1 | aft | 2018-09 | monthly, all history | 148409 | 13035 | 0.805 | 0.028 | -0.002 | 0.056 |
| L1 | aft | 2018-09 | monthly, last 3 months | 48611 | 13035 | 0.801 | 0.024 | -0.029 | 0.091 |
| L2 | cox | 2018-04 | fixed | 41383 | 19381 | 0.707 | 0.000 | 0.000 | 0.000 |
| L2 | cox | 2018-04 | monthly, all history | 41383 | 19381 | 0.707 | 0.000 | 0.000 | 0.000 |
| L2 | cox | 2018-04 | monthly, last 3 months | 41383 | 19381 | 0.707 | 0.000 | 0.000 | 0.000 |
| L2 | cox | 2018-05 | fixed | 41383 | 19897 | 0.722 | 0.000 | 0.000 | 0.000 |
| L2 | cox | 2018-05 | monthly, all history | 56712 | 19897 | 0.689 | -0.032 | -0.041 | -0.023 |
| L2 | cox | 2018-05 | monthly, last 3 months | 39047 | 19897 | 0.690 | -0.031 | -0.040 | -0.022 |
| L2 | cox | 2018-06 | fixed | 41383 | 19256 | 0.742 | 0.000 | 0.000 | 0.000 |
| L2 | cox | 2018-06 | monthly, all history | 75345 | 19256 | 0.746 | 0.003 | -0.007 | 0.014 |
| L2 | cox | 2018-06 | monthly, last 3 months | 39764 | 19256 | 0.752 | 0.010 | -0.004 | 0.024 |
| L2 | cox | 2018-07 | fixed | 41383 | 17537 | 0.742 | 0.000 | 0.000 | 0.000 |
| L2 | cox | 2018-07 | monthly, all history | 93164 | 17537 | 0.762 | 0.020 | 0.012 | 0.028 |
| L2 | cox | 2018-07 | monthly, last 3 months | 37211 | 17537 | 0.769 | 0.028 | 0.017 | 0.036 |
| L2 | cox | 2018-08 | fixed | 41383 | 15270 | 0.781 | 0.000 | 0.000 | 0.000 |
| L2 | cox | 2018-08 | monthly, all history | 112353 | 15270 | 0.796 | 0.016 | -0.001 | 0.036 |
| L2 | cox | 2018-08 | monthly, last 3 months | 36567 | 15270 | 0.810 | 0.029 | 0.009 | 0.050 |
| L2 | cox | 2018-09 | fixed | 41383 | 7777 | 0.825 | 0.000 | 0.000 | 0.000 |
| L2 | cox | 2018-09 | monthly, all history | 132133 | 7777 | 0.822 | -0.003 | -0.021 | 0.014 |
| L2 | cox | 2018-09 | monthly, last 3 months | 35603 | 7777 | 0.798 | -0.027 | -0.090 | 0.021 |
