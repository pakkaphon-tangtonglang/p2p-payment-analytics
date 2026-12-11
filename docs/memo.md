# Purchase-to-pay: where the time goes and what to act on

*BPI Challenge 2019 event log (one company, 251,734 purchase-order items, 2018). One-page memo for
the head of accounts payable. Every number links to a report in `reports/`.*

## What we found

1. **An item takes about 12 weeks from order to first payment.** Median 84 days, P90 136 days for
   the main category (3-way match, invoice before goods receipt), counting open items properly
   (Kaplan-Meier). 24% of items are "slower than typical" (still unpaid on the category's 75th
   percentile day). Matching compliance is high (99.5%), so the problem is time, not control.
   *(reports/da.md)*

2. **Most of the wait is after the invoice arrives, and it is concentrated.** Five vendors hold 51%
   of the slow items, and four of them are Packaging suppliers. Packaging invoices wait a median
   76 days from receipt to payment, against 27 days for Sales, although Packaging invoices arrive
   sooner after the goods (7 days against 19). The delay sits inside the company (payment terms, blocks or runs), not
   at the vendor. *(reports/policy_extras.md)*

3. **The company pays in weekly runs.** Three quarters or more of payments are cleared on a
   Thursday. So the useful question is not "which day will this be paid" but "will it make this
   week's run". *(reports/payment_runs.md)*

## What the models add

- **Weekly run list.** Every Wednesday, each open item gets a probability of being paid in the
  next run. On the held-out period (October 2018 to January 2019) it ranks items with AUC 0.93,
  against 0.81 for a lookup table of the item's state (has goods receipt / invoice, weeks
  waiting). In the large-run weeks about 7 in 10 items it lists are paid, and it finds half or
  more of the items that are. It missed the year-end weeks, when the run moved: the real run
  calendar, which AP knows in advance, should be an input.
- **Payment-time models (survival).** Ordering items by how soon they will be paid: concordance
  0.78 to 0.80 against 0.51 for a per-category average, and an average error of 14 to 15 days
  against 21 to 25. Useful for ranking, not for promising a date: honest 80% intervals are about
  six weeks wide. *(reports/models.md, reports/intervals.md)*
- **Alarms.** The existing worklist rules (invoice without goods receipt; payment block not
  removed) cost more staff time than they save: only about 1 in 4 of the items they flag ends up
  slow. Adding model alarms saves staff time after goods receipt (about 15,000 minutes on the
  check period, with thresholds fixed in advance), but not at order creation. The result depends
  on cost assumptions that only AP can confirm. *(reports/alarms.md)*

## Recommendations

1. **Review the Packaging payment terms and invoice handling first.** It is the single biggest
   lever and needs no model. Check whether 70+ days is the contract or a process delay.
2. **Pilot the weekly run list** for one quarter with the real run calendar as an input, and log
   which listed items AP chased. That log is what a future model needs to learn which actions
   actually help.
3. **Retire or retune the two worklist rules** unless a slow item costs more than about 75 staff
   minutes; give us the real cost of a slow item and of a check.

## Limits

No due dates are in the log, so "slow" means slower than the category's usual time, not late
against a contract. Values are scaled by the data owner (use shares only). Costs are assumptions
with sensitivity tables, not measurements. The held-out period is three months.
