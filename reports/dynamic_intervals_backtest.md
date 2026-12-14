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
| latest 2 weeks | quantile GBM, no vendor terms | 5 | 0.769 | 0.688 | 0.865 | 53.662 | 49.520 | 56.926 |
| latest 2 weeks | quantile GBM + vendor terms | 5 | 0.764 | 0.699 | 0.814 | 52.150 | 42.298 | 56.711 |
| latest 2 weeks | quantile GBM + vendor terms, margin per state | 5 | 0.796 | 0.746 | 0.855 | 54.828 | 48.444 | 58.923 |
| all weeks, split by PO | state baseline (no model) | 5 | 0.801 | 0.702 | 0.894 | 61.899 | 60.453 | 67.328 |
| all weeks, split by PO | quantile GBM, no vendor terms | 5 | 0.795 | 0.700 | 0.877 | 53.362 | 49.652 | 55.046 |
| all weeks, split by PO | quantile GBM + vendor terms | 5 | 0.740 | 0.703 | 0.811 | 46.658 | 43.206 | 53.915 |
| all weeks, split by PO | quantile GBM + vendor terms, margin per state | 5 | 0.740 | 0.705 | 0.808 | 46.758 | 43.246 | 54.146 |
| weeks held out in turn | quantile GBM + vendor terms | 5 | 0.771 | 0.696 | 0.859 | 49.170 | 45.153 | 57.395 |
| weeks held out in turn | quantile GBM + vendor terms, margin per state | 5 | 0.796 | 0.732 | 0.884 | 51.802 | 48.195 | 58.875 |

## By fold (GBM + vendor terms)

| test_week | calibration | method | train_rows | coverage | median_width_to_90 |
|---|---|---|---|---|---|
| 2018-06-20 | latest 2 weeks | quantile GBM + vendor terms | 153653 | 0.767 | 56.711 |
| 2018-06-20 | latest 2 weeks | quantile GBM + vendor terms, margin per state | 153653 | 0.795 | 57.660 |
| 2018-06-20 | all weeks, split by PO | quantile GBM + vendor terms | 181788 | 0.713 | 46.739 |
| 2018-06-20 | all weeks, split by PO | quantile GBM + vendor terms, margin per state | 181788 | 0.714 | 46.821 |
| 2018-06-20 | weeks held out in turn | quantile GBM + vendor terms | 242385 | 0.854 | 57.395 |
| 2018-06-20 | weeks held out in turn | quantile GBM + vendor terms, margin per state | 242385 | 0.852 | 58.875 |
| 2018-06-27 | latest 2 weeks | quantile GBM + vendor terms | 195892 | 0.699 | 55.932 |
| 2018-06-27 | latest 2 weeks | quantile GBM + vendor terms, margin per state | 195892 | 0.746 | 58.923 |
| 2018-06-27 | all weeks, split by PO | quantile GBM + vendor terms | 220222 | 0.703 | 53.915 |
| 2018-06-27 | all weeks, split by PO | quantile GBM + vendor terms, margin per state | 220222 | 0.705 | 54.146 |
| 2018-06-27 | weeks held out in turn | quantile GBM + vendor terms | 293462 | 0.696 | 50.947 |
| 2018-06-27 | weeks held out in turn | quantile GBM + vendor terms, margin per state | 293462 | 0.756 | 54.604 |
| 2018-07-04 | latest 2 weeks | quantile GBM + vendor terms | 242385 | 0.792 | 56.244 |
| 2018-07-04 | latest 2 weeks | quantile GBM + vendor terms, margin per state | 242385 | 0.810 | 57.599 |
| 2018-07-04 | all weeks, split by PO | quantile GBM + vendor terms | 257687 | 0.726 | 45.782 |
| 2018-07-04 | all weeks, split by PO | quantile GBM + vendor terms, margin per state | 257687 | 0.725 | 45.742 |
| 2018-07-04 | weeks held out in turn | quantile GBM + vendor terms | 342652 | 0.705 | 45.153 |
| 2018-07-04 | weeks held out in turn | quantile GBM + vendor terms, margin per state | 342652 | 0.732 | 48.195 |
| 2018-07-11 | latest 2 weeks | quantile GBM + vendor terms | 293462 | 0.750 | 49.566 |
| 2018-07-11 | latest 2 weeks | quantile GBM + vendor terms, margin per state | 293462 | 0.771 | 51.512 |
| 2018-07-11 | all weeks, split by PO | quantile GBM + vendor terms | 296686 | 0.746 | 43.206 |
| 2018-07-11 | all weeks, split by PO | quantile GBM + vendor terms, margin per state | 296686 | 0.749 | 43.246 |
| 2018-07-11 | weeks held out in turn | quantile GBM + vendor terms | 392785 | 0.743 | 46.963 |
| 2018-07-11 | weeks held out in turn | quantile GBM + vendor terms, margin per state | 392785 | 0.757 | 49.040 |
| 2018-10-17 (after T) | latest 2 weeks | quantile GBM + vendor terms | 1035121 | 0.814 | 42.298 |
| 2018-10-17 (after T) | latest 2 weeks | quantile GBM + vendor terms, margin per state | 1035121 | 0.855 | 48.444 |
| 2018-10-17 (after T) | all weeks, split by PO | quantile GBM + vendor terms | 862002 | 0.811 | 43.647 |
| 2018-10-17 (after T) | all weeks, split by PO | quantile GBM + vendor terms, margin per state | 862002 | 0.808 | 43.837 |
| 2018-10-17 (after T) | weeks held out in turn | quantile GBM + vendor terms | 1152022 | 0.859 | 45.391 |
| 2018-10-17 (after T) | weeks held out in turn | quantile GBM + vendor terms, margin per state | 1152022 | 0.884 | 48.297 |

## By item state over the folds

| calibration | method | state | coverage_mean | coverage_min | folds_below_75 | width_to_90_mean |
|---|---|---|---|---|---|---|
| latest 2 weeks | state baseline (no model) | goods received, no invoice | 0.880 | 0.800 | 0 | 60.667 |
| latest 2 weeks | state baseline (no model) | invoice 0-2 weeks ago | 0.817 | 0.689 | 2 | 81.419 |
| latest 2 weeks | state baseline (no model) | invoice 3-7 weeks ago | 0.760 | 0.578 | 2 | 71.071 |
| latest 2 weeks | state baseline (no model) | invoice 8+ weeks ago | 0.678 | 0.292 | 2 | 45.587 |
| latest 2 weeks | state baseline (no model) | no invoice yet | 0.936 | 0.896 | 0 | 45.062 |
| latest 2 weeks | quantile GBM, no vendor terms | goods received, no invoice | 0.850 | 0.770 | 0 | 59.836 |
| latest 2 weeks | quantile GBM, no vendor terms | invoice 0-2 weeks ago | 0.723 | 0.637 | 3 | 56.253 |
| latest 2 weeks | quantile GBM, no vendor terms | invoice 3-7 weeks ago | 0.719 | 0.647 | 4 | 56.721 |
| latest 2 weeks | quantile GBM, no vendor terms | invoice 8+ weeks ago | 0.507 | 0.201 | 4 | 48.696 |
| latest 2 weeks | quantile GBM, no vendor terms | no invoice yet | 0.930 | 0.914 | 0 | 38.610 |
| latest 2 weeks | quantile GBM + vendor terms | goods received, no invoice | 0.785 | 0.689 | 2 | 55.285 |
| latest 2 weeks | quantile GBM + vendor terms | invoice 0-2 weeks ago | 0.626 | 0.528 | 4 | 51.331 |
| latest 2 weeks | quantile GBM + vendor terms | invoice 3-7 weeks ago | 0.722 | 0.656 | 3 | 55.913 |
| latest 2 weeks | quantile GBM + vendor terms | invoice 8+ weeks ago | 0.741 | 0.480 | 2 | 56.609 |
| latest 2 weeks | quantile GBM + vendor terms | no invoice yet | 0.953 | 0.890 | 0 | 45.293 |
| latest 2 weeks | quantile GBM + vendor terms, margin per state | goods received, no invoice | 0.738 | 0.685 | 4 | 53.834 |
| latest 2 weeks | quantile GBM + vendor terms, margin per state | invoice 0-2 weeks ago | 0.690 | 0.616 | 4 | 55.707 |
| latest 2 weeks | quantile GBM + vendor terms, margin per state | invoice 3-7 weeks ago | 0.776 | 0.694 | 2 | 60.137 |
| latest 2 weeks | quantile GBM + vendor terms, margin per state | invoice 8+ weeks ago | 0.897 | 0.812 | 0 | 67.087 |
| latest 2 weeks | quantile GBM + vendor terms, margin per state | no invoice yet | 0.949 | 0.880 | 0 | 44.368 |
| all weeks, split by PO | state baseline (no model) | goods received, no invoice | 0.881 | 0.800 | 0 | 61.899 |
| all weeks, split by PO | state baseline (no model) | invoice 0-2 weeks ago | 0.817 | 0.689 | 2 | 81.451 |
| all weeks, split by PO | state baseline (no model) | invoice 3-7 weeks ago | 0.693 | 0.496 | 3 | 68.516 |
| all weeks, split by PO | state baseline (no model) | invoice 8+ weeks ago | 0.591 | 0.393 | 3 | 44.566 |
| all weeks, split by PO | state baseline (no model) | no invoice yet | 0.934 | 0.896 | 0 | 43.095 |
| all weeks, split by PO | quantile GBM, no vendor terms | goods received, no invoice | 0.845 | 0.807 | 0 | 59.513 |
| all weeks, split by PO | quantile GBM, no vendor terms | invoice 0-2 weeks ago | 0.729 | 0.624 | 3 | 54.893 |
| all weeks, split by PO | quantile GBM, no vendor terms | invoice 3-7 weeks ago | 0.746 | 0.641 | 2 | 55.461 |
| all weeks, split by PO | quantile GBM, no vendor terms | invoice 8+ weeks ago | 0.694 | 0.420 | 3 | 49.676 |
| all weeks, split by PO | quantile GBM, no vendor terms | no invoice yet | 0.923 | 0.910 | 0 | 37.821 |
| all weeks, split by PO | quantile GBM + vendor terms | goods received, no invoice | 0.777 | 0.664 | 2 | 53.170 |
| all weeks, split by PO | quantile GBM + vendor terms | invoice 0-2 weeks ago | 0.590 | 0.497 | 4 | 42.786 |
| all weeks, split by PO | quantile GBM + vendor terms | invoice 3-7 weeks ago | 0.647 | 0.597 | 5 | 46.629 |
| all weeks, split by PO | quantile GBM + vendor terms | invoice 8+ weeks ago | 0.713 | 0.631 | 2 | 49.060 |
| all weeks, split by PO | quantile GBM + vendor terms | no invoice yet | 0.947 | 0.927 | 0 | 38.325 |
| all weeks, split by PO | quantile GBM + vendor terms, margin per state | goods received, no invoice | 0.777 | 0.664 | 2 | 53.170 |
| all weeks, split by PO | quantile GBM + vendor terms, margin per state | invoice 0-2 weeks ago | 0.598 | 0.497 | 4 | 43.266 |
| all weeks, split by PO | quantile GBM + vendor terms, margin per state | invoice 3-7 weeks ago | 0.650 | 0.607 | 5 | 46.874 |
| all weeks, split by PO | quantile GBM + vendor terms, margin per state | invoice 8+ weeks ago | 0.698 | 0.594 | 3 | 48.943 |
| all weeks, split by PO | quantile GBM + vendor terms, margin per state | no invoice yet | 0.947 | 0.927 | 0 | 38.325 |
| weeks held out in turn | quantile GBM + vendor terms | goods received, no invoice | 0.794 | 0.747 | 1 | 56.381 |
| weeks held out in turn | quantile GBM + vendor terms | invoice 0-2 weeks ago | 0.666 | 0.480 | 4 | 48.228 |
| weeks held out in turn | quantile GBM + vendor terms | invoice 3-7 weeks ago | 0.701 | 0.571 | 3 | 49.936 |
| weeks held out in turn | quantile GBM + vendor terms | invoice 8+ weeks ago | 0.727 | 0.541 | 3 | 50.788 |
| weeks held out in turn | quantile GBM + vendor terms | no invoice yet | 0.941 | 0.890 | 0 | 39.444 |
| weeks held out in turn | quantile GBM + vendor terms, margin per state | goods received, no invoice | 0.769 | 0.734 | 3 | 55.163 |
| weeks held out in turn | quantile GBM + vendor terms, margin per state | invoice 0-2 weeks ago | 0.727 | 0.584 | 2 | 51.173 |
| weeks held out in turn | quantile GBM + vendor terms, margin per state | invoice 3-7 weeks ago | 0.753 | 0.648 | 3 | 53.613 |
| weeks held out in turn | quantile GBM + vendor terms, margin per state | invoice 8+ weeks ago | 0.815 | 0.572 | 2 | 58.852 |
| weeks held out in turn | quantile GBM + vendor terms, margin per state | no invoice yet | 0.931 | 0.860 | 0 | 38.109 |
