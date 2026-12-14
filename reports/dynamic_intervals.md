# Weekly payment-day intervals (CQR)

Every Wednesday each open 3-way item gets an 80% interval for the days until its first payment, from what is known at that moment. 91 = not within 90 days (later, deleted or never paid; B3, B10): an interval reaching it reads 'from day X, or later'. Quantile models: sklearn gradient boosting at 10% and 90%, fixed parameters; CQR margin (Romano, Patterson & Candes 2019) from the calibration set. No outcome is censored before day 90 in any set. The last method gives each item state its own margin (Mondrian conformal), so each state, not only the whole, is meant to get 80%; its `cqr_margin_days` is the median of the state margins.

Train: 21 Wednesdays 2018-02-07 to 2018-06-27 (1035121 item-weeks). Calibration: 2018-07-04 and 2018-07-11 (116901). Test: 2018-10-17, the only Wednesday after T with 90 days of follow-up (56008 open items): **one week, so read the test numbers as one draw**.

`median_width_closed` = intervals with both ends within 90 days; `median_width_to_90` = every item, an open end counted to day 90.

| method | cqr_margin_days | coverage_calibration | n | coverage | median_width_closed | share_open_above | median_width_to_90 |
|---|---|---|---|---|---|---|---|
| state baseline (no model) | 0.000 | 0.854 | 56008.000 | 0.893 | 69.932 | 0.657 | 61.492 |
| quantile GBM, no vendor terms | 0.013 | 0.801 | 56008.000 | 0.865 | 52.361 | 0.423 | 49.520 |
| quantile GBM + vendor terms | 0.186 | 0.802 | 56008.000 | 0.814 | 42.087 | 0.480 | 42.298 |
| quantile GBM + vendor terms, margin per state | 2.214 | 0.827 | 56008.000 | 0.855 | 50.854 | 0.357 | 48.444 |

## Width by where the item stands (test)

| method | state | n | coverage | median_width_closed | share_open_above | median_width_to_90 |
|---|---|---|---|---|---|---|
| state baseline (no model) | goods received, no invoice | 13371.000 | 0.951 | nan | 1.000 | 61.492 |
| state baseline (no model) | invoice 0-2 weeks ago | 11802.000 | 0.968 | nan | 1.000 | 81.519 |
| state baseline (no model) | invoice 3-7 weeks ago | 12035.000 | 0.772 | 69.932 | 0.000 | 69.932 |
| state baseline (no model) | invoice 8+ weeks ago | 7195.000 | 0.804 | 42.190 | 0.000 | 42.190 |
| state baseline (no model) | no invoice yet | 11605.000 | 0.928 | nan | 1.000 | 39.617 |
| quantile GBM, no vendor terms | goods received, no invoice | 13371.000 | 0.924 | 60.367 | 0.721 | 55.163 |
| quantile GBM, no vendor terms | invoice 0-2 weeks ago | 11802.000 | 0.838 | 55.497 | 0.144 | 55.792 |
| quantile GBM, no vendor terms | invoice 3-7 weeks ago | 12035.000 | 0.766 | 55.072 | 0.013 | 55.218 |
| quantile GBM, no vendor terms | invoice 8+ weeks ago | 7195.000 | 0.864 | 40.894 | 0.076 | 41.457 |
| quantile GBM, no vendor terms | no invoice yet | 11605.000 | 0.929 | nan | 1.000 | 35.802 |
| quantile GBM + vendor terms | goods received, no invoice | 13371.000 | 0.950 | nan | 1.000 | 52.721 |
| quantile GBM + vendor terms | invoice 0-2 weeks ago | 11802.000 | 0.811 | 48.175 | 0.101 | 47.125 |
| quantile GBM + vendor terms | invoice 3-7 weeks ago | 12035.000 | 0.666 | 42.755 | 0.013 | 42.767 |
| quantile GBM + vendor terms | invoice 8+ weeks ago | 7195.000 | 0.576 | 32.541 | 0.076 | 34.108 |
| quantile GBM + vendor terms | no invoice yet | 11605.000 | 0.960 | nan | 1.000 | 37.071 |
| quantile GBM + vendor terms, margin per state | goods received, no invoice | 13371.000 | 0.870 | 63.805 | 0.471 | 52.535 |
| quantile GBM + vendor terms, margin per state | invoice 0-2 weeks ago | 11802.000 | 0.846 | 52.281 | 0.117 | 51.168 |
| quantile GBM + vendor terms, margin per state | invoice 3-7 weeks ago | 12035.000 | 0.773 | 50.084 | 0.013 | 50.089 |
| quantile GBM + vendor terms, margin per state | invoice 8+ weeks ago | 7195.000 | 0.812 | 44.600 | 0.076 | 45.810 |
| quantile GBM + vendor terms, margin per state | no invoice yet | 11605.000 | 0.958 | nan | 1.000 | 36.885 |

## Examples (test, margin per state; 91 = later than day 90)

| state | from_day | to_day | paid_on_day |
|---|---|---|---|
| invoice 8+ weeks ago | 10.554 | 52.867 | 15.644 |
| invoice 8+ weeks ago | 6.489 | 50.165 | 22.655 |
| invoice 3-7 weeks ago | 53.092 | 76.915 | 79.958 |
| goods received, no invoice | 78.054 | 91.000 | 91.000 |
| invoice 3-7 weeks ago | 4.598 | 54.037 | 9.376 |
| no invoice yet | 32.739 | 91.000 | 78.633 |
| invoice 0-2 weeks ago | 1.488 | 65.971 | 1.288 |
| invoice 0-2 weeks ago | 5.625 | 82.271 | 43.635 |
| invoice 0-2 weeks ago | 10.121 | 72.098 | 22.656 |
| goods received, no invoice | 35.596 | 91.000 | 36.578 |
| goods received, no invoice | 61.762 | 91.000 | 91.000 |
| goods received, no invoice | 77.309 | 91.000 | 91.000 |
