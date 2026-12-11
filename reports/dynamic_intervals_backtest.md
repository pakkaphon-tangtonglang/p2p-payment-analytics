# Backtest: weekly payment-day intervals over several weeks

Each fold stands at a Wednesday W and uses only snapshots whose 90 days of follow-up end by W. Two ways to calibrate, on the same folds:
- `latest 2 weeks`: calibration = the last two such Wednesdays, train = the ones before (the main run's setup). Pre-T folds then have only 5 to 8 train weeks.
- `all weeks, split by PO`: every such Wednesday, split by purchase order (25% of POs to calibration). The calibration scores then see every week's shock (how big the coming payment runs are: the 10% point of days to payment moves between 1.5 and 22.5 days from one Wednesday to the next), not two. But the model's calendar features let it learn those same weeks, so this calibration is too hopeful: kept to show why it fails.
- `weeks held out in turn`: every such Wednesday, in 4 blocks of consecutive weeks; each block is scored by a model fit on the other blocks, so every calibration score comes from a week the model never saw. The test is scored by one model fit on all of them (cross-conformal; GBM + vendor terms only).

The after-T fold is the main run's week (2018-10-17). The vendor-terms prior is the mean over all items paid before T: one number, the same in every fold. Methods as in `dynamic_intervals.md`; 80% asked.

## Over the folds

| calibration | method | folds | coverage_mean | coverage_min | coverage_max | width_to_90_mean | width_to_90_min | width_to_90_max |
|---|---|---|---|---|---|---|---|---|
| latest 2 weeks | state baseline (no model) | 5 | 0.827 | 0.702 | 0.893 | 60.975 | 60.453 | 61.990 |
| latest 2 weeks | quantile GBM, no vendor terms | 5 | 0.774 | 0.688 | 0.869 | 54.460 | 49.535 | 58.848 |
| latest 2 weeks | quantile GBM + vendor terms | 5 | 0.735 | 0.633 | 0.820 | 51.384 | 44.283 | 56.225 |
| latest 2 weeks | quantile GBM + vendor terms, margin per state | 5 | 0.782 | 0.718 | 0.830 | 53.811 | 49.413 | 56.540 |
| all weeks, split by PO | state baseline (no model) | 5 | 0.801 | 0.702 | 0.894 | 61.851 | 60.453 | 67.328 |
| all weeks, split by PO | quantile GBM, no vendor terms | 5 | 0.785 | 0.692 | 0.863 | 52.995 | 48.817 | 56.468 |
| all weeks, split by PO | quantile GBM + vendor terms | 5 | 0.712 | 0.615 | 0.832 | 46.874 | 38.853 | 54.022 |
| all weeks, split by PO | quantile GBM + vendor terms, margin per state | 5 | 0.716 | 0.630 | 0.828 | 46.924 | 38.874 | 53.963 |
| weeks held out in turn | quantile GBM + vendor terms | 5 | 0.778 | 0.670 | 0.871 | 48.800 | 42.914 | 55.192 |
| weeks held out in turn | quantile GBM + vendor terms, margin per state | 5 | 0.807 | 0.737 | 0.892 | 51.810 | 47.479 | 56.572 |

## By fold (GBM + vendor terms)

| test_week | calibration | method | train_rows | coverage | median_width_to_90 |
|---|---|---|---|---|---|
| 2018-06-20 | latest 2 weeks | quantile GBM + vendor terms | 153292 | 0.633 | 50.240 |
| 2018-06-20 | latest 2 weeks | quantile GBM + vendor terms, margin per state | 153292 | 0.718 | 53.097 |
| 2018-06-20 | all weeks, split by PO | quantile GBM + vendor terms | 180009 | 0.689 | 48.939 |
| 2018-06-20 | all weeks, split by PO | quantile GBM + vendor terms, margin per state | 180009 | 0.692 | 49.037 |
| 2018-06-20 | weeks held out in turn | quantile GBM + vendor terms | 241831 | 0.835 | 55.192 |
| 2018-06-20 | weeks held out in turn | quantile GBM + vendor terms, margin per state | 241831 | 0.832 | 56.572 |
| 2018-06-27 | latest 2 weeks | quantile GBM + vendor terms | 195437 | 0.690 | 54.937 |
| 2018-06-27 | latest 2 weeks | quantile GBM + vendor terms, margin per state | 195437 | 0.778 | 56.540 |
| 2018-06-27 | all weeks, split by PO | quantile GBM + vendor terms | 222729 | 0.656 | 54.022 |
| 2018-06-27 | all weeks, split by PO | quantile GBM + vendor terms, margin per state | 222729 | 0.655 | 53.963 |
| 2018-06-27 | weeks held out in turn | quantile GBM + vendor terms | 292815 | 0.670 | 52.378 |
| 2018-06-27 | weeks held out in turn | quantile GBM + vendor terms, margin per state | 292815 | 0.761 | 55.238 |
| 2018-07-04 | latest 2 weeks | quantile GBM + vendor terms | 241831 | 0.778 | 56.225 |
| 2018-07-04 | latest 2 weeks | quantile GBM + vendor terms, margin per state | 241831 | 0.785 | 56.269 |
| 2018-07-04 | all weeks, split by PO | quantile GBM + vendor terms | 256247 | 0.615 | 38.853 |
| 2018-07-04 | all weeks, split by PO | quantile GBM + vendor terms, margin per state | 256247 | 0.630 | 38.874 |
| 2018-07-04 | weeks held out in turn | quantile GBM + vendor terms | 341917 | 0.716 | 42.914 |
| 2018-07-04 | weeks held out in turn | quantile GBM + vendor terms, margin per state | 341917 | 0.737 | 47.479 |
| 2018-07-11 | latest 2 weeks | quantile GBM + vendor terms | 292815 | 0.753 | 51.236 |
| 2018-07-11 | latest 2 weeks | quantile GBM + vendor terms, margin per state | 292815 | 0.797 | 53.736 |
| 2018-07-11 | all weeks, split by PO | quantile GBM + vendor terms | 296237 | 0.770 | 46.024 |
| 2018-07-11 | all weeks, split by PO | quantile GBM + vendor terms, margin per state | 296237 | 0.775 | 46.034 |
| 2018-07-11 | weeks held out in turn | quantile GBM + vendor terms | 391967 | 0.797 | 46.134 |
| 2018-07-11 | weeks held out in turn | quantile GBM + vendor terms, margin per state | 391967 | 0.813 | 49.545 |
| 2018-10-17 (after T) | latest 2 weeks | quantile GBM + vendor terms | 1033565 | 0.820 | 44.283 |
| 2018-10-17 (after T) | latest 2 weeks | quantile GBM + vendor terms, margin per state | 1033565 | 0.830 | 49.413 |
| 2018-10-17 (after T) | all weeks, split by PO | quantile GBM + vendor terms | 859192 | 0.832 | 46.532 |
| 2018-10-17 (after T) | all weeks, split by PO | quantile GBM + vendor terms, margin per state | 859192 | 0.828 | 46.714 |
| 2018-10-17 (after T) | weeks held out in turn | quantile GBM + vendor terms | 1150348 | 0.871 | 47.384 |
| 2018-10-17 (after T) | weeks held out in turn | quantile GBM + vendor terms, margin per state | 1150348 | 0.892 | 50.215 |

## By item state over the folds

| calibration | method | state | coverage_mean | coverage_min | folds_below_75 | width_to_90_mean |
|---|---|---|---|---|---|---|
| latest 2 weeks | state baseline (no model) | goods received, no invoice | 0.880 | 0.800 | 0 | 60.667 |
| latest 2 weeks | state baseline (no model) | invoice 0-2 weeks ago | 0.817 | 0.689 | 2 | 81.419 |
| latest 2 weeks | state baseline (no model) | invoice 3-7 weeks ago | 0.761 | 0.579 | 2 | 71.071 |
| latest 2 weeks | state baseline (no model) | invoice 8+ weeks ago | 0.678 | 0.292 | 2 | 45.587 |
| latest 2 weeks | state baseline (no model) | no invoice yet | 0.936 | 0.896 | 0 | 45.062 |
| latest 2 weeks | quantile GBM, no vendor terms | goods received, no invoice | 0.857 | 0.819 | 0 | 60.922 |
| latest 2 weeks | quantile GBM, no vendor terms | invoice 0-2 weeks ago | 0.735 | 0.625 | 3 | 57.380 |
| latest 2 weeks | quantile GBM, no vendor terms | invoice 3-7 weeks ago | 0.727 | 0.671 | 3 | 57.279 |
| latest 2 weeks | quantile GBM, no vendor terms | invoice 8+ weeks ago | 0.500 | 0.215 | 4 | 47.657 |
| latest 2 weeks | quantile GBM, no vendor terms | no invoice yet | 0.933 | 0.923 | 0 | 39.772 |
| latest 2 weeks | quantile GBM + vendor terms | goods received, no invoice | 0.779 | 0.653 | 2 | 56.248 |
| latest 2 weeks | quantile GBM + vendor terms | invoice 0-2 weeks ago | 0.611 | 0.505 | 4 | 50.426 |
| latest 2 weeks | quantile GBM + vendor terms | invoice 3-7 weeks ago | 0.658 | 0.534 | 4 | 51.260 |
| latest 2 weeks | quantile GBM + vendor terms | invoice 8+ weeks ago | 0.626 | 0.408 | 4 | 51.541 |
| latest 2 weeks | quantile GBM + vendor terms | no invoice yet | 0.968 | 0.948 | 0 | 45.992 |
| latest 2 weeks | quantile GBM + vendor terms, margin per state | goods received, no invoice | 0.746 | 0.641 | 3 | 54.336 |
| latest 2 weeks | quantile GBM + vendor terms, margin per state | invoice 0-2 weeks ago | 0.676 | 0.565 | 4 | 54.741 |
| latest 2 weeks | quantile GBM + vendor terms, margin per state | invoice 3-7 weeks ago | 0.703 | 0.616 | 4 | 54.871 |
| latest 2 weeks | quantile GBM + vendor terms, margin per state | invoice 8+ weeks ago | 0.879 | 0.809 | 0 | 65.092 |
| latest 2 weeks | quantile GBM + vendor terms, margin per state | no invoice yet | 0.964 | 0.942 | 0 | 44.935 |
| all weeks, split by PO | state baseline (no model) | goods received, no invoice | 0.881 | 0.800 | 0 | 61.851 |
| all weeks, split by PO | state baseline (no model) | invoice 0-2 weeks ago | 0.817 | 0.689 | 2 | 81.442 |
| all weeks, split by PO | state baseline (no model) | invoice 3-7 weeks ago | 0.693 | 0.497 | 3 | 68.511 |
| all weeks, split by PO | state baseline (no model) | invoice 8+ weeks ago | 0.591 | 0.393 | 3 | 45.718 |
| all weeks, split by PO | state baseline (no model) | no invoice yet | 0.936 | 0.896 | 0 | 44.893 |
| all weeks, split by PO | quantile GBM, no vendor terms | goods received, no invoice | 0.822 | 0.743 | 1 | 58.601 |
| all weeks, split by PO | quantile GBM, no vendor terms | invoice 0-2 weeks ago | 0.723 | 0.588 | 3 | 54.719 |
| all weeks, split by PO | quantile GBM, no vendor terms | invoice 3-7 weeks ago | 0.744 | 0.631 | 2 | 55.492 |
| all weeks, split by PO | quantile GBM, no vendor terms | invoice 8+ weeks ago | 0.677 | 0.406 | 3 | 49.994 |
| all weeks, split by PO | quantile GBM, no vendor terms | no invoice yet | 0.923 | 0.907 | 0 | 37.826 |
| all weeks, split by PO | quantile GBM + vendor terms | goods received, no invoice | 0.725 | 0.648 | 3 | 54.892 |
| all weeks, split by PO | quantile GBM + vendor terms | invoice 0-2 weeks ago | 0.556 | 0.422 | 4 | 43.655 |
| all weeks, split by PO | quantile GBM + vendor terms | invoice 3-7 weeks ago | 0.626 | 0.454 | 5 | 46.740 |
| all weeks, split by PO | quantile GBM + vendor terms | invoice 8+ weeks ago | 0.707 | 0.482 | 3 | 49.483 |
| all weeks, split by PO | quantile GBM + vendor terms | no invoice yet | 0.941 | 0.930 | 0 | 38.766 |
| all weeks, split by PO | quantile GBM + vendor terms, margin per state | goods received, no invoice | 0.732 | 0.655 | 3 | 55.043 |
| all weeks, split by PO | quantile GBM + vendor terms, margin per state | invoice 0-2 weeks ago | 0.563 | 0.429 | 4 | 43.900 |
| all weeks, split by PO | quantile GBM + vendor terms, margin per state | invoice 3-7 weeks ago | 0.640 | 0.516 | 5 | 46.894 |
| all weeks, split by PO | quantile GBM + vendor terms, margin per state | invoice 8+ weeks ago | 0.689 | 0.463 | 3 | 49.197 |
| all weeks, split by PO | quantile GBM + vendor terms, margin per state | no invoice yet | 0.941 | 0.930 | 0 | 38.766 |
| weeks held out in turn | quantile GBM + vendor terms | goods received, no invoice | 0.809 | 0.770 | 0 | 56.309 |
| weeks held out in turn | quantile GBM + vendor terms | invoice 0-2 weeks ago | 0.677 | 0.489 | 4 | 47.829 |
| weeks held out in turn | quantile GBM + vendor terms | invoice 3-7 weeks ago | 0.705 | 0.558 | 2 | 48.909 |
| weeks held out in turn | quantile GBM + vendor terms | invoice 8+ weeks ago | 0.729 | 0.516 | 2 | 49.665 |
| weeks held out in turn | quantile GBM + vendor terms | no invoice yet | 0.946 | 0.913 | 0 | 40.145 |
| weeks held out in turn | quantile GBM + vendor terms, margin per state | goods received, no invoice | 0.772 | 0.683 | 2 | 55.166 |
| weeks held out in turn | quantile GBM + vendor terms, margin per state | invoice 0-2 weeks ago | 0.737 | 0.585 | 2 | 50.987 |
| weeks held out in turn | quantile GBM + vendor terms, margin per state | invoice 3-7 weeks ago | 0.756 | 0.638 | 2 | 52.794 |
| weeks held out in turn | quantile GBM + vendor terms, margin per state | invoice 8+ weeks ago | 0.875 | 0.677 | 1 | 58.501 |
| weeks held out in turn | quantile GBM + vendor terms, margin per state | no invoice yet | 0.939 | 0.891 | 0 | 38.839 |
