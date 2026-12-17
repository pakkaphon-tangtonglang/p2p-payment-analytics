# Purchase-to-pay: where the time goes, and which invoices make this week's payment run

![Overview page of the dashboard](docs/img/dashboard_overview.png)

This project follows one company's purchase orders from order to payment and asks two
questions an accounts-payable (AP) team would ask: why do payments take so long, and which
invoices should we chase first? It uses the
[BPI Challenge 2019](https://doi.org/10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1) event
log: 251,734 purchase-order items and 1.6 million events from 2018.

For a non-technical reader there is a one-page memo ([docs/memo.md](docs/memo.md)). There is
also a Power BI dashboard and a live API
(https://pakkaphon-p2p-payment-analytics.azurewebsites.net/docs).

## At a glance

| | |
|---|---|
| **Data** | BPI Challenge 2019 event log: 251,734 purchase-order items, 1.6M events, XES to Parquet to DuckDB SQL marts |
| **Findings** | Matching compliance 99.5%, but payment takes a median of 85 days (P90 155). Five vendors hold 51% of slow items. Payments go out in weekly runs |
| **Models** | Survival models (Kaplan-Meier, Cox, AFT, xgbse) at order, goods receipt and invoice, chosen on rolling folds before the test. A vendor-history baseline beat them (concordance 0.90 vs 0.81 at order creation), so the API answers with it first |
| **Weekly run** | Classifier for "paid in the next 7 days": AUC 0.93 vs 0.81 for a lookup baseline |
| **Uncertainty** | Split-conformal 80% intervals: coverage 0.80 at order creation (6,418 test items) |
| **Delivery** | 3-page Power BI dashboard, FastAPI in Docker on Azure App Service, CI with Ruff, pyright strict, import-linter and pytest (golden fixtures, leakage tests) |

## The question

In purchase-to-pay, a company orders goods, receives them, gets an invoice and pays it. The log
records each step with a timestamp. AP wants to know where the time goes, whether the process
is under control, and which open invoices are worth chasing. The log has no due dates, so
"slow" here means slower than usual for the item's category: still unpaid on the category's
75th-percentile day. By that definition about one item in four is slow.

## How I got there

Each answer led to the next question. The steps below follow that order, and each section
opens with its step.

![Seven questions, each leading to the next](docs/img/reasoning/step0.png)

## What the data shows

Most items are "3-way match, invoice before goods receipt", and the numbers below are for that
category unless they say otherwise ([reports/da.md](reports/da.md)).

![Step 1: control or time](docs/img/reasoning/step1.png)

Control is not the problem. Matching compliance in this category is 99.5% of complete items
(97.1% with the stricter order-matched check used in earlier work). The problem is time.

![Step 2: how long until an item is paid](docs/img/reasoning/step2.png)

An item takes about 12 weeks from order to first payment: a median of 85 days and a P90 of 155
days. A plain median over finished items (77 days) is too short, because it leaves out the
items still open at the end of the log. Here open items are censored and deleted items count as
never paid (Aalen-Johansen). Counting deleted items as merely unfinished would give 84 and 136
days.

![Step 3: which items are slow, and whose](docs/img/reasoning/step3.png)

Half of the slow items come from five vendors. Among items created from late July to early
October 2018, five vendors hold 51% of the slow items, and four of them supply Packaging. Two
of the five are slow on more than 9 in 10 of their items, the other three on about two in
three. In the same period, paid Packaging invoices waited a median of 76 days from receipt to
payment, against 28 days for Sales, even though Packaging invoices arrived sooner after the
goods (7 days against 19). That looks like long payment terms rather than a broken process,
but the log has no due dates to confirm it
([reports/policy_extras.md](reports/policy_extras.md),
[reports/terms_alarms.md](reports/terms_alarms.md)).

![Vendors page: Pareto of slow items](docs/img/dashboard_vendors.png)

![Step 4: when the money is paid](docs/img/reasoning/step4.png)

The company pays in weekly runs. In 11 of 13 months over 95% of payments were cleared on a
Thursday or a Friday: Thursday until August, then Friday for 44 to 83% of payments in
September, October, December and January. So the useful question for AP is not "which day will
this be paid" but "will it make this week's run".

## Predicting when an item will be paid

![Step 5: can a model predict the payment time](docs/img/reasoning/step5.png)

Survival models predict P(paid within 30, 60 and 90 days) at three moments in an item's life:
when the order is created (L0), at the first goods receipt (L1) and at the first invoice (L2).
Each model sees only events up to that moment. The candidates were Kaplan-Meier, Cox, AFT and
xgbse, in that order. A model replaced the simpler one only when the bootstrap CI of its gain
was above zero in two rolling folds before 2018-10-11 (T), and the choice was saved before the
test after T was scored ([reports/models.md](reports/models.md)).

The selected models do much better than Kaplan-Meier per category (C 0.51). An independent
review then found a simpler baseline that does better still: look up how fast this vendor's
past items were paid. On the test, the vendor's history orders items better at every stage
(concordance to day 60: 0.90 against 0.81 at order creation, 0.87 against 0.78 at goods
receipt, 0.82 against 0.79 at invoice; the first two hold when vendors are resampled). On items
paid within 90 days it also misses by fewer days (10 against 20 at order creation, 9 against
14, 10 against 12). Had it been a candidate on the selection folds, the selection rule would
have picked it at every stage ([reports/vendor_baseline.md](reports/vendor_baseline.md),
[reports/vendor_baseline_folds.md](reports/vendor_baseline_folds.md)). The served models were
not swapped after seeing this. Instead the API answers with the vendor's history first.

## Which items make this week's run

![Payment runs page](docs/img/dashboard_payment_runs.png)

Every Wednesday, each open item gets a probability of being paid in the next 7 days. On the
held-out period (October 2018 to January 2019) the classifier ranks items with AUC 0.93,
against 0.81 for a lookup table of the item's state. Week to week it is uneven: over 13 weeks,
the median week has 58% of listed items paid and finds 48% of the paid ones, and two weeks found
almost none. It failed in the year-end weeks, when the run moved. The real run calendar, which
AP knows in advance, should be an input ([reports/payment_runs.md](reports/payment_runs.md)).

## Alarms do not pay yet

![Step 6: are alarms worth it](docs/img/reasoning/step6.png)

The existing worklist rules flag about 4 items for every 1 that ends up slow, so they cost more
staff time than they save. Model alarms after goods receipt look like a saving (about 15,000
minutes on the check period), but 79% of them go to vendors that are usually slow (on at least
half of their past items), where chasing cannot beat the contract. Counting only the items
slower than their vendor's usual, nearly every alarm policy loses time. The first thing to do
is check those vendors' contract terms ([reports/alarms.md](reports/alarms.md),
[reports/terms_alarms.md](reports/terms_alarms.md)). The staff-time costs are assumptions, and
the reports include sensitivity tables.

## How sure the dates are

![Step 7: how sure a predicted date is](docs/img/reasoning/step7.png)

Neither the models nor the vendor's history can promise a date, so the answers come with 80%
intervals. The interval levels are split-conformal (Candès, Lei & Ren 2023), calibrated on
items followed at least 90 days before T, whose outcome within 90 days is therefore known. On
the test items followed 90 days, the intervals held 0.80 of outcomes at L0 (6,418 items), 0.77
at L1 (1,613) and 0.81 at L2 (only 210), against 0.93, 0.89 and 0.77 for the model's own 10 to
90% points. About two in three L0 intervals are open above ("day X or later")
([reports/intervals.md](reports/intervals.md)).

A second version updates every Wednesday from what is known that day (quantile gradient
boosting with conformalized quantile regression). Its 80% range is about eight weeks wide,
counting only to day 90: 57 days on average, against 61 for a lookup of the item's state with
no model. About two in five ranges are open above. With a margin per item state recalibrated
on the latest two weeks, it held about 80% over the 5-week backtest (78 to 84% in single weeks;
the weeks share most open items, so these are not five independent checks)
([reports/dynamic_intervals_backtest.md](reports/dynamic_intervals_backtest.md)).

## The API

The selected models, the vendor history and the interval levels are packed into one JSON
bundle and served with FastAPI (`api/main.py`, [src/p2p/ml/serving.py](src/p2p/ml/serving.py)).

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "landmark": "L1", "item_category": "3-way match, invoice before GR",
  "vendor": "vendorID_0120", "document_type": "Standard PO", "company": "companyID_0000",
  "spend_area": "Packaging", "value_eur": 950, "po_items": 3,
  "days_create_to_landmark": 12, "days_create_to_gr": 12, "days_open_today": 140
}'
```

To call the live version, replace `http://127.0.0.1:8000` with
https://pakkaphon-p2p-payment-analytics.azurewebsites.net. It runs on the free App Service plan
(F1, Indonesia Central), which sleeps when idle: the first call after a pause takes about 30
seconds, and it stops for the rest of the day once it has used its 60 CPU minutes.

The answer leads with `history`: P(paid within 30, 60 and 90 days) and the median from the
vendor's own past items at that landmark (its category's when the vendor has fewer than 30).
After it come the selected model's probabilities and median, the 80% interval (null past day
90), P(slow), the alarm (null at L0, where the tuned threshold is 1.0 and it can never fire),
the three features that push the prediction most (coefficient times distance from the train
mean, which is the exact SHAP value of a linear predictor), any worklist rule that the "today"
fields trigger, and notes on what the answer could not use. When `history` and the model
disagree, trust `history` for the payment time. The model block is there for its reasons and
P(slow).

Bad input gets a 422: unknown fields, NaN or infinity, values far outside the log (for example
above 1 billion EUR), text where a yes/no or a count is expected, and facts that contradict
each other or the landmark. A spend area, document type or company not seen in training counts
as the most common one, as rare ones do in training, and `notes` says so. `/health` reports a
hash of the loaded bundle, so you can tell which version is live.

Some caveats before trusting the numbers:

- The interval levels were calibrated for a model fit before 2018-05-19 (the only way to have
  items followed 90 days before T) and reused for the served fit before T, so the test coverage
  belongs to that earlier fit.
- The alarm thresholds were tuned on fold 2 and reused for the fit before T. In fold 2 most
  train items had no vendor history yet (a label appears on the category's P75 day, 112 to 129
  days after the order), which may be why the L0 threshold came out at 1.0.
- The API reads each vendor's history from one table frozen at T, while the main test read it
  as of each item. Scored the deployed way, the test C drops by at most 0.002 and MAE-PO rises
  by at most 0.1 day ([reports/serving_test_gap.md](reports/serving_test_gap.md)).
- The models were trained on 2018 data. This is a demonstration, not a production service;
  retrain before real use ([reports/drift.md](reports/drift.md)).

The bundle is plain JSON (coefficients, baselines, vendor history), so serving needs numpy but
no survival library. `serving_build` refuses to write it unless it reproduces the fitted models
on every train row and requests built from train rows encode exactly as training did
(`serving_parity.py`).

## How the results were kept honest

The split is by time, not random. Train is items created before T, seen as of T. Model choice
used two rolling folds before T, and the test after T was scored after the choice was saved;
the choice was not changed afterwards. The code can rerun the test (`--test-only`), so this
rests on the commit history, not on a lock.

No feature looks ahead. Each landmark model sees only events at or before its landmark, and
vendor history uses only what was known before each order. Tests check both.

Definitions came before results, and the decision log says what changed after. "Slow", the
selection rule and the cost assumptions were written down before the models were fit. Some
were changed or added after seeing results: the signal-check rule (C1), after every landmark
failed it, and E1 to E9 ([docs/decision-log.md](docs/decision-log.md)). Problems found later,
such as the weak Kaplan-Meier baseline and alarm savings that came from usually slow vendors,
are reported as found.

Some limits remain. The test period follows items about 99 days, too short to see the
75th-percentile day (112 days), so alarms are reported on fold 3, which also took part in model
selection, and intervals are checked only on the few test items followed 90 days. About 0.6 of
2-way items and 0.2 of after-GR items are never paid, so the models answer "P(paid within 30,
60 or 90 days)" and report no median past day 90.

Checks run as code: Ruff, pyright strict, import-linter layer contracts, sqlfluff and pytest
(golden fixtures, leakage tests, API contract tests) run in `check.ps1` / `make check` and in
GitHub Actions (`.github/workflows/check.yml`).

## What is in the repo

| Part | Where | Read first |
|---|---|---|
| Data pipeline: XES to Parquet to DuckDB SQL (cases, compliance, worklist rules) | `src/p2p/ingest`, `src/p2p/transform`, `sql/` | `sql/02_cases.sql` |
| Process analysis: variants, DFGs, throughput, deviations, rework, impact | `src/p2p/analysis` | [reports/da.md](reports/da.md) |
| Survival models at three landmarks (order, goods receipt, invoice) | `src/p2p/ml/landmark_models.py` | [reports/models.md](reports/models.md) |
| Cost-based alarms vs worklist rules | `src/p2p/ml/alarms.py`, `policy_extras.py` | [reports/alarms.md](reports/alarms.md), [reports/policy_extras.md](reports/policy_extras.md) |
| Models vs the vendor's own history | `vendor_baseline.py` | [reports/vendor_baseline.md](reports/vendor_baseline.md), [reports/vendor_baseline_folds.md](reports/vendor_baseline_folds.md) |
| Alarms when slowness is the vendor's contract terms | `terms_alarms.py` | [reports/terms_alarms.md](reports/terms_alarms.md) |
| Conformal 80% intervals, drift and retraining | `intervals.py`, `drift.py` | [reports/intervals.md](reports/intervals.md), [reports/drift.md](reports/drift.md) |
| Weekly 80% intervals (quantile GBM + CQR), 5-week backtest | `dynamic_intervals*.py` | [reports/dynamic_intervals_backtest.md](reports/dynamic_intervals_backtest.md) |
| Weekly payment-run classifier | `src/p2p/ml/payment_runs.py` | [reports/payment_runs.md](reports/payment_runs.md) |
| Model-serving API (FastAPI) | `api/main.py`, `src/p2p/ml/serving.py` | [reports/serving_test_gap.md](reports/serving_test_gap.md) |
| Power BI dashboard (3 pages: overview, vendors, payment runs) | `powerbi/powerbi1.pbip`, `src/p2p/analysis/powerbi.py` | below |
| Decisions (definitions locked before results) | [docs/decision-log.md](docs/decision-log.md) | |

## Run it

Use Python 3.12 (scikit-survival and xgbse do not install on 3.13).

```bash
python -m venv .venv && .venv/Scripts/activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements-lock.txt -e .
# download BPI_Challenge_2019.xes (link below) to data/raw/
python -m p2p.ingest.run          # XES -> Parquet (MD5 and row counts checked)
python -m p2p.transform.run       # cases and marts (DuckDB SQL), slow labels still empty
python -m p2p.ml.slow_labels_run  # P75/P90 from the train view -> slow labels in the cases mart
python -m p2p.analysis.run        # reports/da.md
python -m p2p.ml.landmark_models_run && python -m p2p.ml.alarms_run   # models, alarms
python -m p2p.ml.payment_runs_run # weekly run classifier
```

Each of the other reports has its own `python -m p2p.ml.<name>_run` (see the module's
docstring).

### Dashboard

```bash
python -m p2p.analysis.powerbi    # star schema -> data/processed/marts/powerbi/*.parquet
```

Then open `powerbi/powerbi1.pbip` in Power BI Desktop. It is a Power BI project (TMDL for the
model, PBIR JSON for the pages), so changes show up in a diff. Before refreshing, set the Power
Query parameter `DataFolder` (Home > Transform data > Edit parameters) to your copy of the
parquet folder.

The pages read the tables that `p2p.analysis.powerbi` exports, built from the same SQL as
[reports/da.md](reports/da.md) and [reports/payment_runs.md](reports/payment_runs.md).
`tests/test_powerbi.py` checks the vendor table's SQL on a small example, not every card against
the reports. Some dashboard numbers cover a different period from the memo's. The top-5 vendor
share is 49% on the dashboard (every item with a slow label, created up to about late September
2018) and 51% in the memo (items created late July to early October 2018). The
invoice-to-payment wait is 69 against 26 days on the dashboard (whole log) and 76 against 28 in
the memo. The Payment runs cards are medians over the 13 test weeks: model AUC 0.94 (pooled 0.93
in the memo), baseline AUC 0.80 (0.798; pooled 0.81), 58% of picked items paid and 48% of paid
items picked. The baseline is the item-state lookup table of
[reports/payment_runs.md](reports/payment_runs.md). Re-run `python -m p2p.analysis.powerbi` and
refresh the dashboard after the payment-run report changes, or its weekly table goes stale. The
dashboard calls a vendor "usually slow" over the whole log, while the models use only what was
known before each item was created (E5 in the decision log).

### API

```bash
python -m p2p.ml.serving_build    # fit the selected models before T -> models/serving_bundle.json
uvicorn api.main:app --reload     # docs at http://127.0.0.1:8000/docs
```

Or in a container (about 240 MB of packages: `requirements-api.txt` has no pandas, survival
library or torch, and `tests/test_api_image.py` checks that the serving code imports nothing
else):

```bash
docker build -t p2p-api .
docker run -p 8000:8000 p2p-api
```

The live app is deployed with `infra/deploy.ps1` (`infra/main.bicep`).

## Not done yet

- A Databricks Free Edition + MLflow version of the pipeline is planned but not started.
- The live API has no sign-in or rate limit. It is a free-tier demo, and heavy use stops it for
  the rest of the day (60 CPU minutes).

## Related work

- Earlier BPIC 2019 work reports a median of about 64 days (Weytjens & De Weerdt 2021), about
  77 days (ProcessLens dashboard) and 72 to 91 days for the first cycle (BPIC 2019 report by
  CKM). This repo reports 85 days for the main category (84 with deletes censored) and 77 days
  over finished items only, which is how most earlier work measured it. Definitions differ
  (first payment vs case end, filters), so the comparison is a sanity check, not a ranking.
- Cost model of the alarms: Fahrenkrog-Petersen et al., "Fire Now, Fire Later" (KAIS 2022).
- Competing risks (deleted items): Fine & Gray (1999); van Geloven et al. (BMJ 2022).
- Conformal survival intervals: CiPOT (Qi et al., NeurIPS 2024); Candès, Lei & Ren (2023).

## Data and licence

BPI Challenge 2019 by B.F. van Dongen, 4TU.ResearchData, CC BY 4.0
(https://data.4tu.nl/articles/dataset/BPI_Challenge_2019/12715853). The data owner scaled the
monetary values, so read them as shares. The raw log (about 729 MB) is not in the repo.
