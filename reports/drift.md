# Does retraining help? (drift, data before T only)

Models: the C6 selection (L0: cox, L1: aft, L2: cox). Cohorts = 3-way items whose PO was created in one month from 2018-05 to 2018-09, followed to T (2018-10-11). `fixed` = trained once on items created before 2018-05-01; `monthly` = retrained at each cohort's start on all history or on the last 3 months. Uno's C at tau = 30 days; gain over `fixed` with a paired PO-bootstrap 95% CI. The test after T is not used, so the answer can still decide how the final model is retrained.

## Summary (CI of the gain over `fixed` above 0 = better, below 0 = worse)

- L0, monthly, all history: better in 1, worse in 0, unclear in 4 of 5 cohorts
- L0, monthly, last 3 months: better in 3, worse in 0, unclear in 2 of 5 cohorts
- L1, monthly, all history: better in 1, worse in 0, unclear in 4 of 5 cohorts
- L1, monthly, last 3 months: better in 1, worse in 1, unclear in 3 of 5 cohorts
- L2, monthly, all history: better in 3, worse in 0, unclear in 2 of 5 cohorts
- L2, monthly, last 3 months: better in 3, worse in 0, unclear in 2 of 5 cohorts

## Uno's C per cohort

| landmark | cohort | fixed | monthly, all history | monthly, last 3 months |
|---|---|---|---|---|
| L0 | 2018-05 | 0.795 | 0.795 | 0.796 |
| L0 | 2018-06 | 0.788 | 0.817 | 0.835 |
| L0 | 2018-07 | 0.816 | 0.832 | 0.859 |
| L0 | 2018-08 | 0.840 | 0.845 | 0.867 |
| L0 | 2018-09 | 0.827 | 0.818 | 0.848 |
| L1 | 2018-05 | 0.792 | 0.792 | 0.747 |
| L1 | 2018-06 | 0.770 | 0.781 | 0.788 |
| L1 | 2018-07 | 0.809 | 0.816 | 0.814 |
| L1 | 2018-08 | 0.816 | 0.820 | 0.814 |
| L1 | 2018-09 | 0.800 | 0.805 | 0.801 |
| L2 | 2018-05 | 0.689 | 0.689 | 0.690 |
| L2 | 2018-06 | 0.699 | 0.746 | 0.752 |
| L2 | 2018-07 | 0.698 | 0.762 | 0.769 |
| L2 | 2018-08 | 0.769 | 0.796 | 0.810 |
| L2 | 2018-09 | 0.830 | 0.822 | 0.798 |

## Gains with CIs

| landmark | model | cohort | strategy | n_train | n_cohort | c_index | c_gain_vs_fixed | c_gain_lo | c_gain_hi |
|---|---|---|---|---|---|---|---|---|---|
| L0 | cox | 2018-05 | fixed | 83774 | 21479 | 0.795 | 0.000 | 0.000 | 0.000 |
| L0 | cox | 2018-05 | monthly, all history | 83774 | 21479 | 0.795 | 0.000 | 0.000 | 0.000 |
| L0 | cox | 2018-05 | monthly, last 3 months | 63746 | 21479 | 0.796 | 0.001 | -0.003 | 0.006 |
| L0 | cox | 2018-06 | fixed | 83774 | 21141 | 0.788 | 0.000 | 0.000 | 0.000 |
| L0 | cox | 2018-06 | monthly, all history | 105265 | 21141 | 0.817 | 0.029 | 0.012 | 0.048 |
| L0 | cox | 2018-06 | monthly, last 3 months | 65518 | 21141 | 0.835 | 0.047 | 0.031 | 0.066 |
| L0 | cox | 2018-07 | fixed | 83774 | 19887 | 0.816 | 0.000 | 0.000 | 0.000 |
| L0 | cox | 2018-07 | monthly, all history | 126440 | 19887 | 0.832 | 0.016 | -0.004 | 0.031 |
| L0 | cox | 2018-07 | monthly, last 3 months | 63420 | 19887 | 0.859 | 0.043 | 0.026 | 0.062 |
| L0 | cox | 2018-08 | fixed | 83774 | 18989 | 0.840 | 0.000 | 0.000 | 0.000 |
| L0 | cox | 2018-08 | monthly, all history | 146326 | 18989 | 0.845 | 0.005 | -0.007 | 0.016 |
| L0 | cox | 2018-08 | monthly, last 3 months | 62316 | 18989 | 0.867 | 0.027 | 0.010 | 0.047 |
| L0 | cox | 2018-09 | fixed | 83774 | 16789 | 0.827 | 0.000 | 0.000 | 0.000 |
| L0 | cox | 2018-09 | monthly, all history | 165389 | 16789 | 0.818 | -0.009 | -0.031 | 0.007 |
| L0 | cox | 2018-09 | monthly, last 3 months | 59887 | 16789 | 0.848 | 0.021 | -0.020 | 0.067 |
| L1 | aft | 2018-05 | fixed | 68793 | 20580 | 0.792 | 0.000 | 0.000 | 0.000 |
| L1 | aft | 2018-05 | monthly, all history | 68793 | 20580 | 0.792 | 0.000 | 0.000 | 0.000 |
| L1 | aft | 2018-05 | monthly, last 3 months | 49926 | 20580 | 0.747 | -0.046 | -0.075 | -0.013 |
| L1 | aft | 2018-06 | fixed | 68793 | 20267 | 0.770 | 0.000 | 0.000 | 0.000 |
| L1 | aft | 2018-06 | monthly, all history | 89738 | 20267 | 0.781 | 0.011 | 0.003 | 0.021 |
| L1 | aft | 2018-06 | monthly, last 3 months | 51907 | 20267 | 0.788 | 0.018 | 0.008 | 0.030 |
| L1 | aft | 2018-07 | fixed | 68793 | 18657 | 0.809 | 0.000 | 0.000 | 0.000 |
| L1 | aft | 2018-07 | monthly, all history | 110524 | 18657 | 0.816 | 0.006 | -0.004 | 0.015 |
| L1 | aft | 2018-07 | monthly, last 3 months | 51163 | 18657 | 0.814 | 0.005 | -0.003 | 0.013 |
| L1 | aft | 2018-08 | fixed | 68793 | 17167 | 0.816 | 0.000 | 0.000 | 0.000 |
| L1 | aft | 2018-08 | monthly, all history | 130382 | 17167 | 0.820 | 0.004 | -0.005 | 0.012 |
| L1 | aft | 2018-08 | monthly, last 3 months | 51215 | 17167 | 0.814 | -0.002 | -0.015 | 0.009 |
| L1 | aft | 2018-09 | fixed | 68793 | 13035 | 0.800 | 0.000 | 0.000 | 0.000 |
| L1 | aft | 2018-09 | monthly, all history | 148409 | 13035 | 0.805 | 0.005 | -0.022 | 0.027 |
| L1 | aft | 2018-09 | monthly, last 3 months | 48611 | 13035 | 0.801 | 0.001 | -0.028 | 0.033 |
| L2 | cox | 2018-05 | fixed | 56712 | 19897 | 0.689 | 0.000 | 0.000 | 0.000 |
| L2 | cox | 2018-05 | monthly, all history | 56712 | 19897 | 0.689 | 0.000 | 0.000 | 0.000 |
| L2 | cox | 2018-05 | monthly, last 3 months | 39047 | 19897 | 0.690 | 0.001 | -0.004 | 0.006 |
| L2 | cox | 2018-06 | fixed | 56712 | 19256 | 0.699 | 0.000 | 0.000 | 0.000 |
| L2 | cox | 2018-06 | monthly, all history | 75345 | 19256 | 0.746 | 0.047 | 0.031 | 0.060 |
| L2 | cox | 2018-06 | monthly, last 3 months | 39764 | 19256 | 0.752 | 0.053 | 0.035 | 0.073 |
| L2 | cox | 2018-07 | fixed | 56712 | 17537 | 0.698 | 0.000 | 0.000 | 0.000 |
| L2 | cox | 2018-07 | monthly, all history | 93164 | 17537 | 0.762 | 0.064 | 0.049 | 0.080 |
| L2 | cox | 2018-07 | monthly, last 3 months | 37211 | 17537 | 0.769 | 0.071 | 0.056 | 0.088 |
| L2 | cox | 2018-08 | fixed | 56712 | 15270 | 0.769 | 0.000 | 0.000 | 0.000 |
| L2 | cox | 2018-08 | monthly, all history | 112353 | 15270 | 0.796 | 0.027 | 0.005 | 0.050 |
| L2 | cox | 2018-08 | monthly, last 3 months | 36567 | 15270 | 0.810 | 0.040 | 0.018 | 0.062 |
| L2 | cox | 2018-09 | fixed | 56712 | 7777 | 0.830 | 0.000 | 0.000 | 0.000 |
| L2 | cox | 2018-09 | monthly, all history | 132133 | 7777 | 0.822 | -0.009 | -0.036 | 0.012 |
| L2 | cox | 2018-09 | monthly, last 3 months | 35603 | 7777 | 0.798 | -0.033 | -0.108 | 0.015 |
