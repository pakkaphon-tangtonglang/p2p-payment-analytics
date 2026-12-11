# Weekly payment-day intervals (CQR)

Every Wednesday each open 3-way item gets an 80% interval for the days until its first payment, from what is known at that moment. 91 = not within 90 days (later, deleted or never paid; B3, B10): an interval reaching it reads 'from day X, or later'. Quantile models: sklearn gradient boosting at 10% and 90%, fixed parameters; CQR margin (Romano, Patterson & Candes 2019) from the calibration set. No outcome is censored before day 90 in any set. The last method gives each item state its own margin (Mondrian conformal), so each state, not only the whole, is meant to get 80%; its `cqr_margin_days` is the median of the state margins.

Train: 21 Wednesdays 2018-02-07 to 2018-06-27 (1033565 item-weeks). Calibration: 2018-07-04 and 2018-07-11 (116783). Test: 2018-10-17, the only Wednesday after T with 90 days of follow-up (55955 open items): **one week, so read the test numbers as one draw**.

`median_width_closed` = intervals with both ends within 90 days; `median_width_to_90` = every item, an open end counted to day 90.

| method | cqr_margin_days | coverage_calibration | n | coverage | median_width_closed | share_open_above | median_width_to_90 |
|---|---|---|---|---|---|---|---|
| state baseline (no model) | 0.000 | 0.854 | 55955.000 | 0.893 | 69.932 | 0.657 | 61.492 |
| quantile GBM, no vendor terms | 0.215 | 0.800 | 55955.000 | 0.869 | 53.095 | 0.425 | 49.535 |
| quantile GBM + vendor terms | 1.545 | 0.800 | 55955.000 | 0.820 | 46.715 | 0.390 | 44.283 |
| quantile GBM + vendor terms, margin per state | 1.808 | 0.834 | 55955.000 | 0.830 | 52.521 | 0.389 | 49.413 |

## Width by where the item stands (test)

| method | state | n | coverage | median_width_closed | share_open_above | median_width_to_90 |
|---|---|---|---|---|---|---|
| state baseline (no model) | goods received, no invoice | 13358.000 | 0.951 | nan | 1.000 | 61.492 |
| state baseline (no model) | invoice 0-2 weeks ago | 11797.000 | 0.968 | nan | 1.000 | 81.519 |
| state baseline (no model) | invoice 3-7 weeks ago | 12028.000 | 0.772 | 69.932 | 0.000 | 69.932 |
| state baseline (no model) | invoice 8+ weeks ago | 7188.000 | 0.804 | 42.190 | 0.000 | 42.190 |
| state baseline (no model) | no invoice yet | 11584.000 | 0.928 | nan | 1.000 | 39.617 |
| quantile GBM, no vendor terms | goods received, no invoice | 13358.000 | 0.924 | 63.506 | 0.724 | 57.226 |
| quantile GBM, no vendor terms | invoice 0-2 weeks ago | 11797.000 | 0.854 | 56.162 | 0.152 | 56.747 |
| quantile GBM, no vendor terms | invoice 3-7 weeks ago | 12028.000 | 0.764 | 54.434 | 0.013 | 54.603 |
| quantile GBM, no vendor terms | invoice 8+ weeks ago | 7188.000 | 0.868 | 43.039 | 0.076 | 43.629 |
| quantile GBM, no vendor terms | no invoice yet | 11584.000 | 0.930 | nan | 1.000 | 35.849 |
| quantile GBM + vendor terms | goods received, no invoice | 13358.000 | 0.886 | 59.008 | 0.591 | 52.517 |
| quantile GBM + vendor terms | invoice 0-2 weeks ago | 11797.000 | 0.849 | 54.281 | 0.138 | 53.158 |
| quantile GBM + vendor terms | invoice 3-7 weeks ago | 12028.000 | 0.682 | 43.940 | 0.013 | 43.958 |
| quantile GBM + vendor terms | invoice 8+ weeks ago | 7188.000 | 0.646 | 36.553 | 0.079 | 38.012 |
| quantile GBM + vendor terms | no invoice yet | 11584.000 | 0.968 | nan | 1.000 | 38.073 |
| quantile GBM + vendor terms, margin per state | goods received, no invoice | 13358.000 | 0.806 | 56.382 | 0.575 | 49.776 |
| quantile GBM + vendor terms, margin per state | invoice 0-2 weeks ago | 11797.000 | 0.851 | 54.743 | 0.147 | 53.684 |
| quantile GBM + vendor terms, margin per state | invoice 3-7 weeks ago | 12028.000 | 0.725 | 48.203 | 0.013 | 48.221 |
| quantile GBM + vendor terms, margin per state | invoice 8+ weeks ago | 7188.000 | 0.809 | 53.038 | 0.081 | 53.449 |
| quantile GBM + vendor terms, margin per state | no invoice yet | 11584.000 | 0.960 | nan | 1.000 | 36.528 |

## Examples (test, margin per state; 91 = later than day 90)

| state | from_day | to_day | paid_on_day |
|---|---|---|---|
| invoice 0-2 weeks ago | 38.974 | 81.751 | 43.635 |
| no invoice yet | 30.030 | 91.000 | 51.339 |
| goods received, no invoice | 26.062 | 79.656 | 36.578 |
| no invoice yet | 30.930 | 91.000 | 91.000 |
| goods received, no invoice | 20.021 | 79.656 | 91.000 |
| invoice 3-7 weeks ago | 2.925 | 58.313 | 9.376 |
| no invoice yet | 35.784 | 91.000 | 79.958 |
| goods received, no invoice | 60.038 | 91.000 | 91.000 |
| no invoice yet | 35.724 | 91.000 | 91.000 |
| goods received, no invoice | 29.677 | 79.656 | 57.548 |
| no invoice yet | 66.542 | 91.000 | 79.958 |
| invoice 3-7 weeks ago | 3.096 | 58.313 | 9.376 |
