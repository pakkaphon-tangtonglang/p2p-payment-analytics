# Purchase-to-pay: where the time goes and what to act on

*BPI Challenge 2019 event log (one company, 251,734 purchase-order items, 2018). One-page memo for
the head of accounts payable. Every number links to a report in `reports/`.*

## What we found

1. **An item takes about 12 weeks from order to first payment.** Median 84 days, P90 136 days for
   the main category (3-way match, invoice before goods receipt), counting open items properly
   (Kaplan-Meier). Matching compliance is high (99.5% of complete items; 97.1% with the stricter order-matched
   check of earlier work), so the problem is time, not control.
   "Slow" below means still unpaid on the category's 75th-percentile day, so about a quarter of
   items are slow by definition. *(reports/da.md)*

2. **Half of the slow items come from five vendors.** Five vendors hold 51% of the slow items
   (vendors ranked on data before the test period; 49% over the whole 2018 log), and four of them
   are Packaging suppliers. Two of the five are slow on more than 9 in 10 of their items; the
   other three on about half or fewer. Packaging invoices wait a median 76 days from receipt to payment,
   against 27 days for Sales, although they arrive sooner after the goods (7 days against 19).
   That pattern looks like long payment terms, not a broken process; the log has no due dates to
   confirm it. *(reports/policy_extras.md, reports/terms_alarms.md)*

3. **The company pays in weekly runs.** In 11 of 13 months over 95% of payments were cleared on a
   Thursday or a Friday: Thursday until August, then Friday for 44-83% of payments in
   September, October, December and January. So the useful question is not "which day will this be paid" but "will it make this
   week's run". *(reports/payment_runs.md, reports/da.md)*

## What the models add

- **Weekly run list.** Every Wednesday, each open item gets a probability of being paid in the
  next run. On the held-out period (October 2018 to January 2019) it ranks items with AUC 0.93,
  against 0.81 for a lookup table of the item's state. Its list is uneven from week to week: over
  the 13 weeks, the median week has 58% of listed items paid and finds 24% of the paid ones
  (best week 64% and 71%). It failed in the year-end weeks, when the run moved: the real run
  calendar, which AP knows in advance, should be an input. *(reports/payment_runs.md)*
- **Payment time: the vendor's own history does at least as well as the models.** Looking up
  how fast this vendor's past items were paid orders items better than the selected survival
  models at order creation and at invoice (concordance 0.83 against 0.80, and 0.82 against 0.79)
  and misses by fewer days at every stage (9 to 12 against 14 to 15 days). On the selection
  periods the models never beat it (worse error everywhere, worse or tied ordering), so the
  selection rule would have picked the vendor's history had it been a candidate. Neither can
  promise a date: an honest 80% range, updated weekly, is about seven weeks wide.
  *(reports/vendor_baseline.md, reports/vendor_baseline_folds.md,
  reports/dynamic_intervals_backtest.md)*
- **Alarms do not pay once contract terms are taken into account.** The existing worklist rules
  cost more staff time than they save (about 1 in 4 flagged items ends up slow). Model alarms
  after goods receipt look like a saving (about 15,000 minutes on the check period), but 79% of
  them go to vendors that are slow almost every time, where chasing cannot beat the contract.
  Counting only items slower than their vendor's usual, nearly every alarm policy loses time.
  *(reports/alarms.md, reports/terms_alarms.md)*

## Recommendations

1. **Review the payment terms of the few usually-slow vendors (mostly Packaging) first.** It is
   the single biggest lever and needs no model: check whether 70+ days is the contract or a
   process delay.
2. **Do not deploy alarms yet.** Ask for due dates; with them, "late" can mean late against the
   contract, and alarms can be judged on items a check can actually fix.
3. **Pilot the weekly run list** for one quarter with the real run calendar as an input, and log
   which listed items AP chased. That log is what a future model needs to learn which actions
   actually help.

## Limits

No due dates are in the log, so "slow" means slower than the category's usual time, not late
against a contract. Alarm and interval results come from a validation period that was also used
to choose the models (the held-out period is too short to see the 75th-percentile day), so they
are not a clean out-of-sample test. Values are scaled by the data owner (use shares only). Costs
are assumptions with sensitivity tables, not measurements. The held-out period is three months.
