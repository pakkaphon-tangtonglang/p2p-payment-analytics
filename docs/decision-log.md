# Decisions

The code cites these codes (for example `# B4`, `decision log C6`). Business definitions (B),
model rules (C) and cost assumptions (D) were fixed **before** the models were fit; group E was
decided after the results, and says so. Each line: what was chosen, and why.

## A. Technical
- **A1** Python 3.12: scikit-survival, xgbse and survshap do not install on 3.13.
- **A2** numpy < 2 (xgbse, lifelines), so pyarrow is pinned to 22.
- **A3** pyright strict with pandas stubs; `reportUnknown*` stays a warning (untyped libraries).
- **A4** Survival libraries are called only in `p2p.ml.survival_adapters` (import-linter contract),
  so every model has one typed interface and can be swapped.

## B. Business definitions
- **B1** A case ends at its **first payment** (first Clear Invoice that pays something, B11).
- **B2** Consignment items are not in the payment model (no invoice per item); the process side
  measures Create → first goods receipt for them.
- **B3** Deleted items: censored at the delete on the process side (Aalen-Johansen for curves).
  The models use the Fine-Gray "censoring-complete" form: a deleted item stays at risk, unpaid,
  until the set's censoring date, so Cox on it is Fine-Gray. Checked: 1 − KM on train differs
  from the CIF by 1.9 points at day 90, above the 1-point trigger set in advance.
- **B4** **"Slower than usual"** = still open and unpaid on the category's P75 day (Kaplan-Meier
  on the training view, then locked); P90 = urgent (180 days when the curve never reaches P90).
  Not "late" in the accounting sense: the log has no due dates. Deleted items are never slow.
- **B5** Compliance per item category, the order of GR / IR / payment checked before every
  payment on complete items only (as in the BPIC 2019 report by CKM).
- **B6** Keep every PO; the log ends 2019-01-18 (the odd 1948–2020 dates are vendor document dates).
- **B7** One headline number: days from Create to first payment.
- **B8** Several goods receipts / invoices / payments are matched by order (k-th with k-th):
  there are no invoice numbers.
- **B9** Fine rules behind the golden fixtures (ties broken by file order, cancelled events, …).
- **B10** Some items are never paid (about 0.6 of 2-way, 0.2 of after-GR items), so models
  answer **P(paid within 30/60/90 days)** and never report a median or mean past day 90.
- **B11** A Clear Invoice whose invoices were all cancelled is not a payment.
- **B12** Variants: exact activity sequence (main) and repeats collapsed (secondary).
- **B13** Rework = Change Price, Change Quantity and the three cancel activities.

## C. Models (locked before any model result)
- **C1** Signal check before building models: KM vs a 3-feature Cox, pass = Uno's C gain ≥ 0.03
  and MAE-PO gain ≥ 10% with the PO-bootstrap 95% CI above 0, in folds 2 and 3 (cutoffs
  2018-05-19, 2018-07-27; fold 1 report only); data before T, censored at T; τ = 60 days;
  leakage alarm when C > 0.90 or MAE gain > 60%. **Changed once after the first results, and
  reported as such:** MAE-PO clipped at day 90 (B10), and the outcome shuffle became a
  permutation test with p ≤ 0.05 over 19 shuffles. Then locked. Result: L0 passed, L1/L2 did not
  (with only 3 features), so every landmark went on to C6.
- **C2** Landmarks L0 (Create), L1 (first GR), L2 (first IR); 3-way categories only, 2-way keeps KM.
- **C3** No calendar features (one year of data: the month gives away the follow-up); the IR
  weekday is allowed at L2.
- **C4** Order KM → Cox → AFT → xgbse; the simpler model wins a tie.
- **C5** Other activities are features only if they happened at or before the landmark (by time
  and file order); vendor-side document dates are excluded (they pre-date the system event).
- **C6** A model replaces KM only when the 95% PO-bootstrap CI of **both** gains (Uno's C and
  MAE-PO) is above 0 in **both** folds 2 and 3. Selected: L0 Cox, L1 AFT, L2 Cox.

## D. Worklist rules and costs
- **D1** Rules: (a) invoice but no goods receipt for > 7 days; (b) payment block not removed
  > 7 days after GR; (d) open past P90. 7 days = the first full week past the train P90.
  The "invoice ≠ PO value" rule was dropped: net worth cannot tell a price variance from split
  invoicing.
- **D2** No "paid in the next run" rule: payments are weekly, but only 3.4% are paid on the first
  Thursday after both GR and IR.
- **D3** Payments to deleted items (4 items) are a flag, not a compliance failure.
- **D4** Costs in staff minutes, converted at the end (EUR 0.45 / THB 3 per minute): with both
  sides in minutes, the wage cancels in the alarm threshold.
- **D5** Handling one alarm or rule hit = 10 minutes (sensitivity 5/10/20).
- **D6** A slow item nobody chased = 30 extra minutes (15–60), plus the break-even ratio.
- **D7** Cost model of Fahrenkrog-Petersen et al. (2022): an intervention prevents a slow outcome
  with probability 0.5; thresholds tuned on fold 2, reported on fold 3.
- **D8** No "price changed after invoice" rule (weak, ~1% of items); it is a model feature.
- **D9** Survival predictions are not snapped to the next payment day.

## E. After the results (2026-12-11, reviewable)
- **E1** Keep B4 as it is, although Packaging's long contractual terms make many of its items
  "slow": changing the target after seeing the results would fit the target to the results.
  The stage breakdown per spend area is reported instead; with due dates, slow = past due.
- **E2** The main test of L2 uses τ = 60 (its test follows the after-GR category only 79 days);
  the rule in code: the longest of 30/60/90 days every category reaches.
- **E3** Alarm results: the fold-2 tuned threshold is the headline; the cost-formula threshold
  q* = 0.67 is shown next to it but not chosen because it looked better on fold 3.
- **E4** The weekly payment-run classifier is a second DS result; it does not contradict D9
  (a 7-day window from Wednesday covers a run moved from Thursday to Friday).
- **E5** (after an independent review, 2026-12-12) Slowness that is a vendor's contract terms
  cannot be fixed by chasing. B4 stays the label; alarm savings are also computed counting a
  slow item as fixable only when its vendor is not usually slow (smoothed slow rate known before
  the order >= 0.5; sensitivity 0.3 / 0.7), with a policy that skips those vendors. Decided
  after seeing results, so reported next to the original, not instead of it.
- **E6** (2026-12-12) The API answers first with the vendor's own payment history (Kaplan-Meier of
  vendors with at least 30 train items at the landmark, else the category's), because on the
  selection folds the selection rule would have picked it at every landmark. The selected
  models stay in the answer for reasons, P(slow) and the interval. Decided after the test.
- **E7** (2026-12-15, audit round 3, the user asked for the research-based fix) E2 gets a
  second condition: a horizon is scored only while the scored set's censoring survival
  G(h) >= 0.2 (no IPCW weight above 5). At day 90 the test had 441 of 40,754 L1 items still
  followed (1/G = 28.5), so a few hundred late items carried Uno's C, AUC and Brier. The main
  test now uses tau = 60 at every landmark (as the selection folds did). Changed after seeing
  the test; the selection is untouched (it never used the test).
- **E8** (2026-12-15, same) Interval levels (B4 rev. intervals) are split-conformal on
  calibration items followed at least 90 days from their landmark (Candes, Lei & Ren 2023,
  c0 = the B10 horizon), not Kaplan-Meier over PIT values, which assumed the censoring point
  in PIT space is independent of the PIT. Fold 3 is followed at most 76 days, so the model is
  now fit before the fold-2 cutoff and calibrated on items from it to T. Test coverage counts
  only test items followed 90 days.
- **E9** (2026-12-15, same) Weekly intervals: train and calibration rows come from two random,
  disjoint halves of the POs (train weeks still before calibration weeks), because the same
  open item a week later carries the same payment day. Dropping only the shared POs from train
  was tried and rejected: it kept the quickly paid items and biased the model. Methods are
  compared on the pre-T folds; the after-T week is read, not used to choose.
