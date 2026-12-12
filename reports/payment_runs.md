# Payment runs: will an open item be paid in this week's run?

Payments come in runs (about 75% of Clear Invoice events on a Thursday over the log, Friday took 44-83% of them in September, October, December and January; together Thursday and Friday hold over 95% in 11 of 13 months; about 90% fall on some 33 run days in 2018). Every Wednesday 00:00 UTC each open 3-way item (created, not paid, not deleted) gets P(paid in the next 7 days) from what is known at that moment.

Train: 1867063 item-weeks from 35 Wednesdays before T (windows end before T, outcomes as of T). Test: 759653 item-weeks from 13 Wednesdays from T on, full log. Baseline = paid share per state cell (category x has GR x has IR x weeks since IR) on train. Model = gradient boosting (sklearn, fixed parameters, not tuned) on the state, age, item attributes and the vendor's implied payment terms (mean log IR-to-payment lag of its items paid before the snapshot), plus the run calendar known at the snapshot (share of the last 4 weeks' payments made in each of those weeks, and the day of the month).

Known limit: the train weeks (February to October 2018) hold no year-end holiday, so the model cannot know that the year-end run moves. Accounts payable knows its run calendar in advance; in production that calendar should be an input.

Test paid share per item-week: 0.068; among items with an IR: 0.127; without one: 0.002.

## Overall on the test

| predictor | auc | brier |
|---|---|---|
| baseline | 0.812 | 0.058 |
| model | 0.932 | 0.047 |

Model minus baseline, 95% bootstrap CI (Brier gain > 0 = model better): `_lo` / `_hi` resample whole POs; `_lo_weeks` / `_hi_weeks` resample whole weeks (13 of them, which differ far more than POs do).

| auc_gain | auc_gain_lo | auc_gain_hi | brier_gain | brier_gain_lo | brier_gain_hi | auc_gain_lo_weeks | auc_gain_hi_weeks |
|---|---|---|---|---|---|---|---|
| 0.119 | 0.114 | 0.124 | 0.011 | 0.010 | 0.012 | 0.086 | 0.155 |

## Per week (the run list: items with P >= 0.5)

| snapshot | open_items | paid_this_run | auc_baseline | auc_model | predicted_paid | precision | recall |
|---|---|---|---|---|---|---|---|
| 2018-10-17 | 55955 | 1016 | 0.723 | 0.928 | 250 | 0.576 | 0.142 |
| 2018-10-24 | 59407 | 8155 | 0.834 | 0.947 | 8963 | 0.643 | 0.707 |
| 2018-10-31 | 55470 | 1620 | 0.845 | 0.955 | 979 | 0.400 | 0.242 |
| 2018-11-07 | 57951 | 5925 | 0.836 | 0.964 | 5067 | 0.731 | 0.625 |
| 2018-11-14 | 56603 | 978 | 0.690 | 0.939 | 256 | 0.723 | 0.189 |
| 2018-11-21 | 59923 | 890 | 0.688 | 0.937 | 215 | 0.586 | 0.142 |
| 2018-11-28 | 63388 | 8301 | 0.874 | 0.945 | 7858 | 0.652 | 0.617 |
| 2018-12-05 | 59399 | 7171 | 0.837 | 0.950 | 4598 | 0.723 | 0.463 |
| 2018-12-12 | 56474 | 1241 | 0.798 | 0.914 | 63 | 0.460 | 0.023 |
| 2018-12-19 | 59468 | 106 | 0.802 | 0.916 | 90 | 0.000 | 0.000 |
| 2018-12-26 | 61690 | 51 | 0.606 | 0.884 | 7736 | 0.004 | 0.588 |
| 2019-01-02 | 61878 | 9757 | 0.795 | 0.882 | 50 | 0.200 | 0.001 |
| 2019-01-09 | 52047 | 6278 | 0.785 | 0.924 | 4318 | 0.538 | 0.370 |
