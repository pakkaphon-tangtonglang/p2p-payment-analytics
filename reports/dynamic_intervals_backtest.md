# Backtest: weekly payment-day intervals over several weeks

Each fold stands at a Wednesday W and uses only snapshots whose 90 days of follow-up end by W. Two ways to calibrate, on the same folds:
- `latest 2 weeks`: calibration = the last two such Wednesdays, train = the ones before (the main run's setup). Pre-T folds then have only 5 to 8 train weeks.
- `all weeks, split by PO`: every such Wednesday, split by purchase order (25% of POs to calibration). The calibration scores then see every week's shock (how big the coming payment runs are: the 10% point of days to payment moves between 1.5 and 22.5 days from one Wednesday to the next), not two. But the model's calendar features let it learn those same weeks, so this calibration is too hopeful: kept to show why it fails.
- `weeks held out in turn`: every such Wednesday, in 4 blocks of consecutive weeks; each block is scored by a model fit on the other blocks, so every calibration score comes from a week the model never saw. The test is scored by one model fit on all of them (cross-conformal; GBM + vendor terms only).

The after-T fold is the main run's week (2018-10-17). The vendor-terms prior is the mean over all items paid before T: one number, the same in every fold. Methods as in `dynamic_intervals.md`; 80% asked.

`latest 2 weeks` and `weeks held out in turn` (E9): the POs are split at random into two halves, one to fit and one to calibrate, so no item is on both sides. The same open item a week later has the same payment day shifted by 7: a model fit on it would have seen the calibration answer, the scores would come out too small and coverage short. In use the train weeks end 90 days before the week scored, so there it cannot happen. Dropping only the shared POs from train was tried and rejected: it keeps the items paid quickly and biased the model (coverage fell). The folds share most open items, so they are not independent draws: read the range, not only the mean.

## Pre-T folds only (where a method may be chosen)

| calibration | method | folds | coverage_mean | coverage_min | coverage_max | width_to_90_mean |
|---|---|---|---|---|---|---|
| latest 2 weeks | state baseline (no model) | 4 | 0.778 | 0.701 | 0.847 | 60.457 |
| latest 2 weeks | quantile GBM, no vendor terms | 4 | 0.777 | 0.681 | 0.825 | 57.005 |
| latest 2 weeks | quantile GBM + vendor terms | 4 | 0.751 | 0.717 | 0.780 | 56.199 |
| latest 2 weeks | quantile GBM + vendor terms, margin per state | 4 | 0.792 | 0.776 | 0.813 | 58.866 |
| all weeks, split by PO | state baseline (no model) | 4 | 0.778 | 0.702 | 0.884 | 60.541 |
| all weeks, split by PO | quantile GBM, no vendor terms | 4 | 0.774 | 0.700 | 0.826 | 53.327 |
| all weeks, split by PO | quantile GBM + vendor terms | 4 | 0.722 | 0.703 | 0.746 | 47.411 |
| all weeks, split by PO | quantile GBM + vendor terms, margin per state | 4 | 0.723 | 0.705 | 0.749 | 47.489 |
| weeks held out in turn | quantile GBM + vendor terms | 4 | 0.683 | 0.550 | 0.781 | 45.363 |
| weeks held out in turn | quantile GBM + vendor terms, margin per state | 4 | 0.718 | 0.577 | 0.791 | 46.734 |

## Over all folds (the after-T week included: read, do not choose on it)

| calibration | method | folds | coverage_mean | coverage_min | coverage_max | width_to_90_mean | width_to_90_min | width_to_90_max |
|---|---|---|---|---|---|---|---|---|
| latest 2 weeks | state baseline (no model) | 5 | 0.798 | 0.701 | 0.878 | 60.664 | 60.453 | 61.494 |
| latest 2 weeks | quantile GBM, no vendor terms | 5 | 0.794 | 0.681 | 0.862 | 55.168 | 47.820 | 62.411 |
| latest 2 weeks | quantile GBM + vendor terms | 5 | 0.760 | 0.717 | 0.793 | 53.476 | 42.583 | 61.756 |
| latest 2 weeks | quantile GBM + vendor terms, margin per state | 5 | 0.802 | 0.776 | 0.844 | 56.701 | 48.040 | 64.668 |
| all weeks, split by PO | state baseline (no model) | 5 | 0.801 | 0.702 | 0.894 | 61.899 | 60.453 | 67.328 |
| all weeks, split by PO | quantile GBM, no vendor terms | 5 | 0.795 | 0.700 | 0.877 | 53.362 | 49.652 | 55.046 |
| all weeks, split by PO | quantile GBM + vendor terms | 5 | 0.740 | 0.703 | 0.811 | 46.658 | 43.206 | 53.915 |
| all weeks, split by PO | quantile GBM + vendor terms, margin per state | 5 | 0.740 | 0.705 | 0.808 | 46.758 | 43.246 | 54.146 |
| weeks held out in turn | quantile GBM + vendor terms | 5 | 0.716 | 0.550 | 0.847 | 45.549 | 27.329 | 55.420 |
| weeks held out in turn | quantile GBM + vendor terms, margin per state | 5 | 0.750 | 0.577 | 0.879 | 47.201 | 26.504 | 57.958 |

## By fold (GBM + vendor terms)

| test_week | calibration | method | train_rows | coverage | median_width_to_90 |
|---|---|---|---|---|---|
| 2018-06-20 | latest 2 weeks | quantile GBM + vendor terms | 75681.000 | 0.774 | 56.787 |
| 2018-06-20 | latest 2 weeks | quantile GBM + vendor terms, margin per state | 75681.000 | 0.801 | 59.862 |
| 2018-06-20 | all weeks, split by PO | quantile GBM + vendor terms | 181788.000 | 0.713 | 46.739 |
| 2018-06-20 | all weeks, split by PO | quantile GBM + vendor terms, margin per state | 181788.000 | 0.714 | 46.821 |
| 2018-06-20 | weeks held out in turn | quantile GBM + vendor terms | nan | 0.781 | 51.370 |
| 2018-06-20 | weeks held out in turn | quantile GBM + vendor terms, margin per state | nan | 0.791 | 52.394 |
| 2018-06-27 | latest 2 weeks | quantile GBM + vendor terms | 94946.000 | 0.717 | 61.756 |
| 2018-06-27 | latest 2 weeks | quantile GBM + vendor terms, margin per state | 94946.000 | 0.813 | 64.668 |
| 2018-06-27 | all weeks, split by PO | quantile GBM + vendor terms | 220222.000 | 0.703 | 53.915 |
| 2018-06-27 | all weeks, split by PO | quantile GBM + vendor terms, margin per state | 220222.000 | 0.705 | 54.146 |
| 2018-06-27 | weeks held out in turn | quantile GBM + vendor terms | nan | 0.687 | 55.420 |
| 2018-06-27 | weeks held out in turn | quantile GBM + vendor terms, margin per state | nan | 0.774 | 57.958 |
| 2018-07-04 | latest 2 weeks | quantile GBM + vendor terms | 124668.000 | 0.780 | 53.591 |
| 2018-07-04 | latest 2 weeks | quantile GBM + vendor terms, margin per state | 124668.000 | 0.776 | 54.950 |
| 2018-07-04 | all weeks, split by PO | quantile GBM + vendor terms | 257687.000 | 0.726 | 45.782 |
| 2018-07-04 | all weeks, split by PO | quantile GBM + vendor terms, margin per state | 257687.000 | 0.725 | 45.742 |
| 2018-07-04 | weeks held out in turn | quantile GBM + vendor terms | nan | 0.715 | 47.336 |
| 2018-07-04 | weeks held out in turn | quantile GBM + vendor terms, margin per state | nan | 0.731 | 50.083 |
| 2018-07-11 | latest 2 weeks | quantile GBM + vendor terms | 147335.000 | 0.734 | 52.664 |
| 2018-07-11 | latest 2 weeks | quantile GBM + vendor terms, margin per state | 147335.000 | 0.777 | 55.984 |
| 2018-07-11 | all weeks, split by PO | quantile GBM + vendor terms | 296686.000 | 0.746 | 43.206 |
| 2018-07-11 | all weeks, split by PO | quantile GBM + vendor terms, margin per state | 296686.000 | 0.749 | 43.246 |
| 2018-07-11 | weeks held out in turn | quantile GBM + vendor terms | nan | 0.550 | 27.329 |
| 2018-07-11 | weeks held out in turn | quantile GBM + vendor terms, margin per state | nan | 0.577 | 26.504 |
| 2018-10-17 (after T) | latest 2 weeks | quantile GBM + vendor terms | 513838.000 | 0.793 | 42.583 |
| 2018-10-17 (after T) | latest 2 weeks | quantile GBM + vendor terms, margin per state | 513838.000 | 0.844 | 48.040 |
| 2018-10-17 (after T) | all weeks, split by PO | quantile GBM + vendor terms | 862002.000 | 0.811 | 43.647 |
| 2018-10-17 (after T) | all weeks, split by PO | quantile GBM + vendor terms, margin per state | 862002.000 | 0.808 | 43.837 |
| 2018-10-17 (after T) | weeks held out in turn | quantile GBM + vendor terms | nan | 0.847 | 46.292 |
| 2018-10-17 (after T) | weeks held out in turn | quantile GBM + vendor terms, margin per state | nan | 0.879 | 49.067 |

## By item state over the folds

| calibration | method | state | coverage_mean | coverage_min | folds_below_75 | width_to_90_mean |
|---|---|---|---|---|---|---|
| latest 2 weeks | state baseline (no model) | goods received, no invoice | 0.857 | 0.759 | 0 | 60.664 |
| latest 2 weeks | state baseline (no model) | invoice 0-2 weeks ago | 0.817 | 0.689 | 2 | 81.424 |
| latest 2 weeks | state baseline (no model) | invoice 3-7 weeks ago | 0.760 | 0.578 | 2 | 70.911 |
| latest 2 weeks | state baseline (no model) | invoice 8+ weeks ago | 0.521 | 0.288 | 4 | 39.077 |
| latest 2 weeks | state baseline (no model) | no invoice yet | 0.935 | 0.890 | 0 | 43.876 |
| latest 2 weeks | quantile GBM, no vendor terms | goods received, no invoice | 0.857 | 0.786 | 0 | 58.702 |
| latest 2 weeks | quantile GBM, no vendor terms | invoice 0-2 weeks ago | 0.717 | 0.571 | 3 | 56.681 |
| latest 2 weeks | quantile GBM, no vendor terms | invoice 3-7 weeks ago | 0.732 | 0.621 | 3 | 58.248 |
| latest 2 weeks | quantile GBM, no vendor terms | invoice 8+ weeks ago | 0.687 | 0.305 | 2 | 55.723 |
| latest 2 weeks | quantile GBM, no vendor terms | no invoice yet | 0.929 | 0.913 | 0 | 39.112 |
| latest 2 weeks | quantile GBM + vendor terms | goods received, no invoice | 0.782 | 0.617 | 2 | 56.976 |
| latest 2 weeks | quantile GBM + vendor terms | invoice 0-2 weeks ago | 0.636 | 0.542 | 4 | 51.613 |
| latest 2 weeks | quantile GBM + vendor terms | invoice 3-7 weeks ago | 0.727 | 0.649 | 3 | 56.322 |
| latest 2 weeks | quantile GBM + vendor terms | invoice 8+ weeks ago | 0.695 | 0.453 | 3 | 62.419 |
| latest 2 weeks | quantile GBM + vendor terms | no invoice yet | 0.949 | 0.894 | 0 | 44.850 |
| latest 2 weeks | quantile GBM + vendor terms, margin per state | goods received, no invoice | 0.769 | 0.686 | 2 | 57.622 |
| latest 2 weeks | quantile GBM + vendor terms, margin per state | invoice 0-2 weeks ago | 0.700 | 0.650 | 4 | 56.440 |
| latest 2 weeks | quantile GBM + vendor terms, margin per state | invoice 3-7 weeks ago | 0.766 | 0.751 | 0 | 58.917 |
| latest 2 weeks | quantile GBM + vendor terms, margin per state | invoice 8+ weeks ago | 0.884 | 0.755 | 0 | 70.745 |
| latest 2 weeks | quantile GBM + vendor terms, margin per state | no invoice yet | 0.943 | 0.882 | 0 | 43.230 |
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
| weeks held out in turn | quantile GBM + vendor terms | goods received, no invoice | 0.740 | 0.635 | 3 | 53.177 |
| weeks held out in turn | quantile GBM + vendor terms | invoice 0-2 weeks ago | 0.625 | 0.463 | 4 | 41.426 |
| weeks held out in turn | quantile GBM + vendor terms | invoice 3-7 weeks ago | 0.644 | 0.347 | 3 | 43.757 |
| weeks held out in turn | quantile GBM + vendor terms | invoice 8+ weeks ago | 0.591 | 0.225 | 4 | 46.322 |
| weeks held out in turn | quantile GBM + vendor terms | no invoice yet | 0.923 | 0.824 | 0 | 39.271 |
| weeks held out in turn | quantile GBM + vendor terms, margin per state | goods received, no invoice | 0.732 | 0.661 | 4 | 53.160 |
| weeks held out in turn | quantile GBM + vendor terms, margin per state | invoice 0-2 weeks ago | 0.672 | 0.492 | 4 | 44.723 |
| weeks held out in turn | quantile GBM + vendor terms, margin per state | invoice 3-7 weeks ago | 0.692 | 0.409 | 2 | 46.517 |
| weeks held out in turn | quantile GBM + vendor terms, margin per state | invoice 8+ weeks ago | 0.734 | 0.224 | 1 | 53.618 |
| weeks held out in turn | quantile GBM + vendor terms, margin per state | no invoice yet | 0.914 | 0.816 | 0 | 37.430 |
