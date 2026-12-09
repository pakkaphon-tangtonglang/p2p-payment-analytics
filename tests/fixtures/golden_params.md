# Golden fixture parameters (fixed; invented for the fixture, NOT real data values)

- log_end (data end / censor date for the fixture): 2019-01-18T13:34:00Z
- Landmark-set cutoff: same as log_end (test-set setting).
- Thresholds per item category (in days, decimal):

| item_category | P75 | P90 |
|---|---|---|
| 3-way match, invoice before GR | 60 | 100 |
| 3-way match, invoice after GR | 70 | NR -> urgent level = 180 days (B4 rule 1.3) |
| 2-way match | NR (no "slow" label) | NR |
| Consignment | not applicable | not applicable |

- Worklist (`golden_worklist.csv`, v3 2026-12-09): each row is a snapshot "today = as_of" using only
  events with timestamp < as_of; rule_d uses the P90 column above (after-GR 180). Rule gaps are 7 days.
  All thresholds are strict (>).

All timestamps are UTC. Durations = (t - t_Create) / 86400 s, decimal days, not rounded.
Round expected decimals to 4 places in the CSV.
- Train/test cutoff T (for the `split` column only): 2018-10-11T00:00:00Z. A PO is "train" if the Create of its earliest item is before T, else "test"; every item of the PO gets the PO's split (B9 3.7). All other expected columns are computed in the test-set setting (observed up to log_end), not censored at T.
