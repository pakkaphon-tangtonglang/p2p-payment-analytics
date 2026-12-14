# Payment runs: will an open item be paid in this week's run?

Payments come in weekly runs, mostly on a Thursday and in some months on a Friday (the per-month weekday shares are computed in sql/08_throughput.sql and shown in reports/da.md; they are not repeated here so they cannot go stale). Every Wednesday 00:00 UTC each open 3-way item (created, not paid, not deleted) gets P(paid in the next 7 days) from what is known at that moment.

Train: 1869449 item-weeks from 35 Wednesdays before T (windows end before T, outcomes as of T). Test: 760578 item-weeks from 13 Wednesdays from T on, full log. Baseline = paid share per state cell (category x has GR x has IR x weeks since IR) on train. Model = gradient boosting (sklearn, fixed parameters, not tuned) on the state, age, item attributes and the vendor's implied payment terms (mean log IR-to-payment lag of its items paid before the snapshot), plus the run calendar known at the snapshot (share of the last 4 weeks' payments made in each of those weeks, and the day of the month).

Known limit: the train weeks (February to October 2018) hold no year-end holiday, so the model cannot know that the year-end run moves. Accounts payable knows its run calendar in advance; in production that calendar should be an input.

Test paid share per item-week: 0.068; among items with an IR: 0.127; without one: 0.002.

## Overall on the test

| predictor | auc | brier |
|---|---|---|
| baseline | 0.812 | 0.058 |
| model | 0.926 | 0.050 |

Model minus baseline, 95% bootstrap CI (Brier gain > 0 = model better): `_lo` / `_hi` resample whole POs; `_lo_weeks` / `_hi_weeks` resample whole weeks (13 of them, which differ far more than POs do).

| auc_gain | auc_gain_lo | auc_gain_hi | brier_gain | brier_gain_lo | brier_gain_hi | auc_gain_lo_weeks | auc_gain_hi_weeks |
|---|---|---|---|---|---|---|---|
| 0.114 | 0.108 | 0.121 | 0.008 | 0.007 | 0.010 | 0.082 | 0.155 |

## Per week (the run list: items with P >= 0.5)

| snapshot | open_items | paid_this_run | auc_baseline | auc_model | predicted_paid | precision | recall |
|---|---|---|---|---|---|---|---|
| 2018-10-17 | 56008 | 1018 | 0.723 | 0.936 | 326 | 0.577 | 0.185 |
| 2018-10-24 | 59465 | 8157 | 0.834 | 0.942 | 9156 | 0.631 | 0.708 |
| 2018-10-31 | 55531 | 1620 | 0.845 | 0.948 | 3311 | 0.336 | 0.687 |
| 2018-11-07 | 58020 | 5926 | 0.837 | 0.956 | 4990 | 0.720 | 0.607 |
| 2018-11-14 | 56680 | 978 | 0.690 | 0.940 | 300 | 0.593 | 0.182 |
| 2018-11-21 | 60006 | 890 | 0.688 | 0.938 | 339 | 0.324 | 0.124 |
| 2018-11-28 | 63475 | 8312 | 0.874 | 0.937 | 9101 | 0.602 | 0.660 |
| 2018-12-05 | 59479 | 7181 | 0.837 | 0.949 | 4831 | 0.711 | 0.478 |
| 2018-12-12 | 56545 | 1241 | 0.798 | 0.915 | 76 | 0.539 | 0.033 |
| 2018-12-19 | 59541 | 106 | 0.802 | 0.924 | 135 | 0.000 | 0.000 |
| 2018-12-26 | 61764 | 51 | 0.606 | 0.876 | 8785 | 0.004 | 0.627 |
| 2019-01-02 | 61952 | 9769 | 0.794 | 0.869 | 65 | 0.015 | 0.000 |
| 2019-01-09 | 52112 | 6284 | 0.785 | 0.928 | 5661 | 0.589 | 0.531 |
