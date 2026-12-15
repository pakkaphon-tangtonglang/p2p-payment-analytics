# Weekly payment-day intervals (CQR)

Every Wednesday each open 3-way item gets an 80% interval for the days until its first payment, from what is known at that moment. 91 = not within 90 days (later, deleted or never paid; B3, B10): an interval reaching it reads 'from day X, or later'. Quantile models: sklearn gradient boosting at 10% and 90%, fixed parameters; CQR margin (Romano, Patterson & Candes 2019) from the calibration set. No outcome is censored before day 90 in any set. The last method gives each item state its own margin (Mondrian conformal), so each state, not only the whole, is meant to get 80%; its `cqr_margin_days` is the median of the state margins.

Train: 21 Wednesdays 2018-02-07 to 2018-06-27 (1035121 item-weeks). Calibration: 2018-07-04 and 2018-07-11 (116901). Test: 2018-10-17, the only Wednesday after T with 90 days of follow-up (56008 open items): **one week, so read the test numbers as one draw**.

`median_width_closed` = intervals with both ends within 90 days; `median_width_to_90` = every item, an open end counted to day 90.

| method | cqr_margin_days | train_rows | calibration_rows | coverage_calibration | n | coverage | median_width_closed | share_open_above | median_width_to_90 |
|---|---|---|---|---|---|---|---|---|---|
| state baseline (no model) | 0.000 | 513838 | 59698 | 0.852 | 56008.000 | 0.878 | 69.944 | 0.657 | 61.494 |
| quantile GBM, no vendor terms | 0.064 | 513838 | 59698 | 0.801 | 56008.000 | 0.862 | 48.575 | 0.479 | 47.820 |
| quantile GBM + vendor terms | 0.882 | 513838 | 59698 | 0.802 | 56008.000 | 0.793 | 44.690 | 0.382 | 42.583 |
| quantile GBM + vendor terms, margin per state | 2.427 | 513838 | 59698 | 0.842 | 56008.000 | 0.844 | 50.886 | 0.383 | 48.040 |

## Width by where the item stands (test)

| method | state | n | coverage | median_width_closed | share_open_above | median_width_to_90 |
|---|---|---|---|---|---|---|
| state baseline (no model) | goods received, no invoice | 13371.000 | 0.951 | nan | 1.000 | 61.494 |
| state baseline (no model) | invoice 0-2 weeks ago | 11802.000 | 0.968 | nan | 1.000 | 81.519 |
| state baseline (no model) | invoice 3-7 weeks ago | 12035.000 | 0.772 | 69.944 | 0.000 | 69.944 |
| state baseline (no model) | invoice 8+ weeks ago | 7195.000 | 0.687 | 42.039 | 0.000 | 42.039 |
| state baseline (no model) | no invoice yet | 11605.000 | 0.928 | nan | 1.000 | 40.492 |
| quantile GBM, no vendor terms | goods received, no invoice | 13371.000 | 0.959 | 66.124 | 0.997 | 56.703 |
| quantile GBM, no vendor terms | invoice 0-2 weeks ago | 11802.000 | 0.835 | 55.573 | 0.142 | 55.958 |
| quantile GBM, no vendor terms | invoice 3-7 weeks ago | 12035.000 | 0.734 | 51.144 | 0.008 | 51.242 |
| quantile GBM, no vendor terms | invoice 8+ weeks ago | 7195.000 | 0.825 | 43.700 | 0.015 | 43.840 |
| quantile GBM, no vendor terms | no invoice yet | 11605.000 | 0.932 | nan | 1.000 | 37.901 |
| quantile GBM + vendor terms | goods received, no invoice | 13371.000 | 0.898 | 59.708 | 0.611 | 52.084 |
| quantile GBM + vendor terms | invoice 0-2 weeks ago | 11802.000 | 0.816 | 52.494 | 0.114 | 51.056 |
| quantile GBM + vendor terms | invoice 3-7 weeks ago | 12035.000 | 0.649 | 42.435 | 0.020 | 42.327 |
| quantile GBM + vendor terms | invoice 8+ weeks ago | 7195.000 | 0.523 | 34.602 | 0.007 | 34.605 |
| quantile GBM + vendor terms | no invoice yet | 11605.000 | 0.966 | nan | 1.000 | 37.160 |
| quantile GBM + vendor terms, margin per state | goods received, no invoice | 13371.000 | 0.877 | 58.018 | 0.609 | 50.575 |
| quantile GBM + vendor terms, margin per state | invoice 0-2 weeks ago | 11802.000 | 0.834 | 55.540 | 0.119 | 54.043 |
| quantile GBM + vendor terms, margin per state | invoice 3-7 weeks ago | 12035.000 | 0.757 | 47.822 | 0.020 | 47.715 |
| quantile GBM + vendor terms, margin per state | invoice 8+ weeks ago | 7195.000 | 0.755 | 48.939 | 0.008 | 48.941 |
| quantile GBM + vendor terms, margin per state | no invoice yet | 11605.000 | 0.964 | nan | 1.000 | 36.278 |

## Examples (test, margin per state; 91 = later than day 90)

| state | from_day | to_day | paid_on_day |
|---|---|---|---|
| invoice 8+ weeks ago | 8.810 | 55.690 | 15.644 |
| invoice 8+ weeks ago | 2.992 | 51.877 | 22.655 |
| invoice 3-7 weeks ago | 70.580 | 81.828 | 79.958 |
| goods received, no invoice | 62.726 | 91.000 | 91.000 |
| invoice 3-7 weeks ago | 0.000 | 52.180 | 9.376 |
| no invoice yet | 36.987 | 91.000 | 78.633 |
| invoice 0-2 weeks ago | 0.000 | 57.987 | 1.288 |
| invoice 0-2 weeks ago | 6.692 | 84.062 | 43.635 |
| invoice 0-2 weeks ago | 8.591 | 89.888 | 22.656 |
| goods received, no invoice | 35.693 | 85.506 | 36.578 |
| goods received, no invoice | 67.021 | 91.000 | 91.000 |
| goods received, no invoice | 72.088 | 91.000 | 91.000 |
