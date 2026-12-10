# 80% payment-day intervals

Models: the C6 selection (L0: cox, L1: aft, L2: cox), fit on 3-way items created before 2018-07-27. Calibration: fold-3 validation items (followed to T). Test: POs created from T, followed to the log's end. Neither is used to fit.

`model's own` = between the model's 10% and 90% points. `conformal` = levels lo/hi chosen on the calibration set so that 80% of its PIT values F_i(t_i) fall between them (Kaplan-Meier over censoring). Coverage is estimated the same way on each set. `hi = inf` / `share_open_above`: the interval reads 'from day X, or later / not within 90 days'. Days stop at 90 (B10).

| landmark | model | levels | lo | hi | n_calibration | n_test | coverage_calibration | coverage_test | median_width_days | share_open_above |
|---|---|---|---|---|---|---|---|---|---|---|
| L0 | cox | model's own | 0.100 | 0.900 | 45450 | 46698 | 0.862 | 0.834 | 56.000 | 0.778 |
| L0 | cox | conformal | 0.159 | 0.858 | 45450 | 46698 | 0.800 | 0.755 | 48.000 | 0.736 |
| L1 | aft | model's own | 0.100 | 0.900 | 34726 | 40754 | 0.853 | 0.837 | 54.000 | 0.650 |
| L1 | aft | conformal | 0.159 | 0.867 | 34726 | 40754 | 0.801 | 0.773 | 44.000 | 0.594 |
| L2 | cox | model's own | 0.100 | 0.900 | 25671 | 34987 | 0.817 | 0.849 | 42.000 | 0.355 |
| L2 | cox | conformal | 0.217 | 0.929 | 25671 | 34987 | 0.800 | 0.831 | 40.000 | 0.409 |

## Examples (random paid test items, conformal interval)

| landmark | item_category | from_day | to_day | paid_on_day |
|---|---|---|---|---|
| L0 | 3-way match, invoice before GR | 37.000 | inf | 91.300 |
| L0 | 3-way match, invoice before GR | 42.000 | inf | 80.600 |
| L0 | 3-way match, invoice before GR | 42.000 | inf | 44.300 |
| L0 | 3-way match, invoice before GR | 43.000 | inf | 68.200 |
| L0 | 3-way match, invoice before GR | 30.000 | 80.000 | 60.500 |
| L0 | 3-way match, invoice before GR | 35.000 | 88.000 | 58.300 |
| L0 | 3-way match, invoice after GR | 39.000 | inf | 63.800 |
| L0 | 3-way match, invoice before GR | 42.000 | inf | 55.300 |
| L1 | 3-way match, invoice before GR | 32.000 | 85.000 | 71.700 |
| L1 | 3-way match, invoice before GR | 44.000 | inf | 78.200 |
| L1 | 3-way match, invoice before GR | 40.000 | inf | 46.400 |
| L1 | 3-way match, invoice before GR | 35.000 | inf | 43.500 |
| L1 | 3-way match, invoice before GR | 29.000 | 79.000 | 55.900 |
| L1 | 3-way match, invoice before GR | 25.000 | 68.000 | 13.600 |
| L1 | 3-way match, invoice before GR | 15.000 | 40.000 | 27.300 |
| L1 | 3-way match, invoice before GR | 26.000 | 71.000 | 38.000 |
| L2 | 3-way match, invoice before GR | 15.000 | 51.000 | 66.600 |
| L2 | 3-way match, invoice before GR | 22.000 | 84.000 | 27.200 |
| L2 | 3-way match, invoice before GR | 15.000 | 51.000 | 43.300 |
| L2 | 3-way match, invoice before GR | 16.000 | 52.000 | 21.800 |
| L2 | 3-way match, invoice before GR | 14.000 | 46.000 | 24.200 |
| L2 | 3-way match, invoice after GR | 10.000 | 41.000 | 10.200 |
| L2 | 3-way match, invoice before GR | 23.000 | inf | 37.200 |
| L2 | 3-way match, invoice before GR | 14.000 | 47.000 | 5.900 |
