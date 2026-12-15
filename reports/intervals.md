# 80% payment-day intervals

Models: the C6 selection (L0: cox, L1: aft, L2: cox), fit on 3-way items created before 2018-05-19. Calibration: items created from then to T, followed to T; only those followed at least 90 days from their landmark count (`n_calibration`), so whether each was paid within 90 days, and when, is known. Test: POs created from T, followed to the log's end; coverage counts its items followed at least 90 days (`n_test_followed`). Neither set is used to fit.

`model's own` = between the model's 10% and 90% points. `conformal` = split-conformal levels lo/hi on the PIT values F_i(t_i) of the calibration items (Candes, Lei & Ren 2023, with the 90-day horizon as c0): at most 10% below lo and at most 10% above hi. An item not paid within 90 days is covered when its interval is open above. Coverage can come out above 80%: 'not paid within 90 days' is one outcome that many items share, and the levels cannot split it. This assumes the kind of item does not change with the calendar inside the calibration window (selection by follow-up is selection by date). `hi = inf` / `share_open_above`: the interval reads 'from day X, or later / not within 90 days'. Days stop at 90 (B10).

| landmark | model | levels | lo | hi | n_calibration | n_test | n_test_followed | coverage_calibration | coverage_test | median_width_days | share_open_above |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L0 | cox | model's own | 0.100 | 0.900 | 38213 | 46698 | 6418 | 0.911 | 0.929 | 62.000 | 0.970 |
| L0 | cox | conformal | 0.124 | 0.641 | 38213 | 46698 | 6418 | 0.800 | 0.804 | 41.000 | 0.649 |
| L1 | aft | model's own | 0.100 | 0.900 | 28093 | 40754 | 1613 | 0.892 | 0.888 | 61.000 | 0.683 |
| L1 | aft | conformal | 0.165 | 0.807 | 28093 | 40754 | 1613 | 0.800 | 0.766 | 40.000 | 0.590 |
| L2 | cox | model's own | 0.100 | 0.900 | 15991 | 34987 | 210 | 0.775 | 0.767 | 54.000 | 0.529 |
| L2 | cox | conformal | 0.070 | 0.873 | 15991 | 34987 | 210 | 0.800 | 0.810 | 53.000 | 0.488 |

## Examples (random paid test items, conformal interval)

| landmark | item_category | from_day | to_day | paid_on_day |
|---|---|---|---|---|
| L0 | 3-way match, invoice before GR | 44.000 | inf | 91.300 |
| L0 | 3-way match, invoice before GR | 37.000 | 80.000 | 80.600 |
| L0 | 3-way match, invoice before GR | 49.000 | inf | 44.300 |
| L0 | 3-way match, invoice before GR | 56.000 | inf | 68.200 |
| L0 | 3-way match, invoice before GR | 35.000 | 77.000 | 60.500 |
| L0 | 3-way match, invoice before GR | 37.000 | 80.000 | 58.300 |
| L0 | 3-way match, invoice after GR | 55.000 | inf | 63.800 |
| L0 | 3-way match, invoice before GR | 44.000 | inf | 55.300 |
| L1 | 3-way match, invoice before GR | 30.000 | 76.000 | 71.700 |
| L1 | 3-way match, invoice before GR | 49.000 | inf | 78.200 |
| L1 | 3-way match, invoice before GR | 34.000 | 87.000 | 46.400 |
| L1 | 3-way match, invoice before GR | 39.000 | inf | 43.500 |
| L1 | 3-way match, invoice before GR | 28.000 | 73.000 | 55.900 |
| L1 | 3-way match, invoice before GR | 25.000 | 64.000 | 13.600 |
| L1 | 3-way match, invoice before GR | 15.000 | 38.000 | 27.300 |
| L1 | 3-way match, invoice before GR | 26.000 | 67.000 | 38.000 |
| L2 | 3-way match, invoice before GR | 16.000 | 67.000 | 66.600 |
| L2 | 3-way match, invoice before GR | 24.000 | inf | 27.200 |
| L2 | 3-way match, invoice before GR | 16.000 | 66.000 | 43.300 |
| L2 | 3-way match, invoice before GR | 16.000 | 75.000 | 21.800 |
| L2 | 3-way match, invoice before GR | 16.000 | 65.000 | 24.200 |
| L2 | 3-way match, invoice after GR | 7.000 | 50.000 | 10.200 |
| L2 | 3-way match, invoice before GR | 24.000 | inf | 37.200 |
| L2 | 3-way match, invoice before GR | 16.000 | 65.000 | 5.900 |
