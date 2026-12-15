# Purchase-to-pay: where the time goes, and which invoices make this week's payment run

Process mining, survival models and a weekly payment-run classifier on the
[BPI Challenge 2019](https://doi.org/10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1)
event log (one company, 251,734 purchase-order items, 1.6 million events, 2018).
One-page memo for a non-technical reader: [docs/memo.md](docs/memo.md).

## สรุปภาษาไทย (อ่าน 2 นาที)

**โจทย์:** บริษัทหนึ่งสั่งซื้อของกว่า 2.5 แสนรายการในปี 2018 ฝ่ายบัญชีเจ้าหนี้ (AP) อยากรู้ว่า
เงินจ่ายช้าเพราะอะไร และควรตามใบไหนก่อน

**สิ่งที่พบ**
- **ใช้เวลาตั้งแต่สั่งซื้อจนจ่ายเงินครั้งแรกประมาณ 12 สัปดาห์:** ค่ามัธยฐาน 85 วันในหมวดหลัก (3-way, ใบแจ้งหนี้มาก่อนรับของ) โดยนับรายการที่ถูกลบว่าไม่มีวันได้จ่าย ส่วนการจับคู่เอกสาร
  (3-way match) ของหมวดหลักถูกต้อง 99.5% ของรายการที่จบแล้ว (97.1% ถ้าใช้วิธีตรวจแบบเข้มของงานเดิม)
  ปัญหาจึงอยู่ที่เวลา ไม่ใช่การควบคุม
- **ครึ่งหนึ่งของรายการช้ามาจาก vendor 5 เจ้า:** 51% ของรายการช้าที่สร้างช่วงปลาย ก.ค.–ต้น ต.ค. 2018
  (ใน dashboard ซึ่งนับทุกรายการที่มี label ช้า คือสร้างถึงราวปลาย ก.ย. 2018 ได้ 49%) 4 ใน 5 อยู่ในหมวด Packaging มี 2 เจ้าที่ช้ากว่า 9 ใน 10 ใบ อีก 3 เจ้าช้าราว 2 ใน 3
  ช่วงเดียวกัน Packaging ใช้เวลา "ได้ใบแจ้งหนี้ → จ่ายเงิน" 76 วัน (Sales 28 วัน; ทั้ง log 69 กับ 26 วัน)
  ลักษณะนี้ดูเป็นเงื่อนไขสัญญามากกว่ากระบวนการพัง
- **บริษัทจ่ายเงินเป็นรอบรายสัปดาห์ (ส่วนใหญ่วันพฤหัส บางเดือนย้ายไปวันศุกร์):** โมเดลที่ทายทุกวันพุธว่า
  "ใบไหนจะทันรอบนี้" ได้ AUC 0.93 เทียบกับ 0.81 ของตารางที่ดูแค่สถานะเอกสาร แต่ผลรายสัปดาห์
  แกว่งมาก และพลาดช่วงปีใหม่
- **ประวัติของ vendor ทายเวลาจ่ายได้ดีกว่าโมเดล survival ทุกจุด:** แค่ดูว่า vendor เจ้านี้เคยได้เงินเร็วแค่ไหน
  ได้ C 0.90 เทียบกับโมเดล 0.81 (ตอนสร้าง PO) 0.87 กับ 0.78 (ตอนรับของ) และ 0.82 กับ 0.79 (ตอนได้ใบแจ้งหนี้)
  ส่วนความคลาดเคลื่อนของรายการที่จ่ายแล้ว ประวัติ vendor พลาดน้อยกว่าทุกจุด (10 กับ 20 วันตอนสร้าง PO)
  ถ้าตอนเลือกโมเดลมี baseline นี้ด้วย กฎการเลือกจะเลือกประวัติ vendor ทุกจุด ช่วง 80% ของวันจ่ายแบบอัปเดตทุกสัปดาห์
  กว้างราว 8 สัปดาห์ (นับถึงวันที่ 90 · แคบกว่าตารางตามสถานะเอกสารแค่ราว 4 วัน และราว 2 ใน 5 ช่วงเปิดด้านบน)
- **การเตือน (alarm) ยังไม่คุ้ม:** กฎที่ใช้อยู่เตือน 4 ใบ ช้าจริงราว 1 ใบ ส่วน alarm จากโมเดล
  ดูเหมือนประหยัดเวลา แต่ 79% ไปตกที่ vendor ที่ช้าเป็นปกติ ถ้านับเฉพาะใบที่ช้าผิดปกติจริง
  แทบทุกแบบขาดทุน สิ่งที่ควรทำก่อนคือตรวจสัญญาของ vendor กลุ่มนี้

**ข้อจำกัด:** log ไม่มีวันครบกำหนดชำระ คำว่า "ช้า" จึงหมายถึงช้ากว่าปกติของหมวด (P75 ราว 1 ใน 4
ช้าโดยนิยาม) ไม่ใช่เลยกำหนดตามสัญญา ต้นทุนต่างๆ เป็นสมมติฐานและมีตาราง sensitivity ประกอบ
ผล alarm และช่วงวันจ่ายวัดบนช่วง validation ที่ใช้เลือกโมเดลด้วย ไม่ใช่ test ที่สะอาด

## What is in the repo

| Part | Where | Read first |
|---|---|---|
| Data pipeline: XES → Parquet → DuckDB SQL (cases, compliance, worklist rules) | `src/p2p/ingest`, `src/p2p/transform`, `sql/` | `sql/02_cases.sql` |
| Process analysis: variants, DFGs, throughput, deviations, rework, impact | `src/p2p/analysis` | [reports/da.md](reports/da.md) |
| Survival models at three landmarks (order, goods receipt, invoice) | `src/p2p/ml/landmark_models.py` | [reports/models.md](reports/models.md) |
| Cost-based alarms vs worklist rules | `src/p2p/ml/alarms.py`, `policy_extras.py` | [reports/alarms.md](reports/alarms.md), [reports/policy_extras.md](reports/policy_extras.md) |
| Models vs the vendor's own history | `vendor_baseline.py` | [reports/vendor_baseline.md](reports/vendor_baseline.md), [reports/vendor_baseline_folds.md](reports/vendor_baseline_folds.md) |
| Alarms when slowness is the vendor's contract terms | `terms_alarms.py` | [reports/terms_alarms.md](reports/terms_alarms.md) |
| Conformal 80% intervals, drift / retraining | `intervals.py`, `drift.py` | [reports/intervals.md](reports/intervals.md), [reports/drift.md](reports/drift.md) |
| Weekly 80% intervals (quantile GBM + CQR), 5-week backtest | `dynamic_intervals*.py` | [reports/dynamic_intervals_backtest.md](reports/dynamic_intervals_backtest.md) |
| Weekly payment-run classifier | `src/p2p/ml/payment_runs.py` | [reports/payment_runs.md](reports/payment_runs.md) |
| Model-serving API (FastAPI) | `api/main.py`, `src/p2p/ml/serving.py` | below, [reports/serving_test_gap.md](reports/serving_test_gap.md) |
| Power BI dashboard (3 pages: overview, vendors, payment runs) | `powerbi/powerbi1.pbip`, `src/p2p/analysis/powerbi.py` | below |
| Decisions (definitions locked before results) | [docs/decision-log.md](docs/decision-log.md) | |

## How the results were kept honest

- **Time split, not random.** Train = items created before 2018-10-11 (T), seen as of T. Model
  choice used two rolling folds before T. The test after T was scored after the choice was
  saved, and the choice was not changed after seeing it. The code can rerun the test
  (`--test-only`), so this rests on the commit history, not on a lock.
- **No look-ahead features.** Each landmark model only sees events at or before its landmark.
  Vendor history uses only what was known before each order. Tests check both.
- **Definitions before results, and what changed after.** "Slow", the selection rule (a model
  replaces Kaplan-Meier only when the bootstrap CI of its gain is above 0 in both folds) and the
  cost assumptions were written down before the models were fit. Some were changed or added
  after seeing results, and the decision log says which: the signal-check rule (C1) after every
  landmark failed it, and E1-E9 ([docs/decision-log.md](docs/decision-log.md)).
- **What was found wrong later, and kept in.** An independent review showed that the main
  test's baseline (Kaplan-Meier per category, C 0.51) was too weak: the vendor's own history
  beats the selected models at every landmark ([reports/vendor_baseline.md](reports/vendor_baseline.md)),
  and on the selection folds the selection rule would have picked it at every landmark
  ([reports/vendor_baseline_folds.md](reports/vendor_baseline_folds.md)),
  and the alarm savings come from vendors that are usually slow (on at least half of their past items)
  ([reports/terms_alarms.md](reports/terms_alarms.md)). Both are reported as found; the served
  models were not swapped after seeing the test.
- **Validation reused.** The test period follows items about 99 days, too short to see the
  75th-percentile day (112 days), so alarms are reported on fold 3, which also took part in
  model selection. Intervals are checked on the few test items followed 90 days.
- **Answers stop at 90 days.** About 0.6 of 2-way items and 0.2 of after-GR items are never
  paid, so the models answer "P(paid within 30/60/90 days)" and do not report medians past day 90.
- **Checks, not prose.** Ruff, pyright strict, import-linter layer contracts, sqlfluff and
  pytest (golden fixtures, leakage and API contract tests) run in `check.ps1` / `make check` and
  in the GitHub Actions workflow (`.github/workflows/check.yml`).

## Run it

Python 3.12 (scikit-survival and xgbse do not install on 3.13).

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

The other reports have their own `python -m p2p.ml.<name>_run` (see each module's docstring).

### Dashboard

```bash
python -m p2p.analysis.powerbi    # star schema -> data/processed/marts/powerbi/*.parquet
```

![Overview page](docs/img/dashboard_overview.png)
![Vendors page: Pareto of slow items](docs/img/dashboard_vendors.png)
![Payment runs page](docs/img/dashboard_payment_runs.png)

Then open `powerbi/powerbi1.pbip` in Power BI Desktop. It is a Power BI project (text files:
TMDL for the model, PBIR JSON for the pages), so changes show up in a diff. The parquet folder
is the Power Query parameter `DataFolder` (Home > Transform data > Edit parameters); set it to
your copy before refreshing. The pages read the tables that `p2p.analysis.powerbi` exports, built from the
same SQL as [reports/da.md](reports/da.md) and [reports/payment_runs.md](reports/payment_runs.md);
`tests/test_powerbi.py` checks the vendor table's SQL on a small example, not every card against
the reports. Periods differ in places: the top-5 vendor share is 49% on the dashboard (every item with
a slow label, i.e. created up to about late September 2018) and 51% in the memo (items created late July to early October 2018); the
invoice-to-payment wait is 69 against 26 days on the dashboard (whole log) and 76 against 28 in
the memo (same period). The "AUC baseline" card is the median of the 13 weekly AUCs (0.798), not
the pooled 0.81 in the memo; the baseline is the item-state lookup table of
[reports/payment_runs.md](reports/payment_runs.md). Vendor "usually slow" there is described over the whole log; the
models use only what was known before each item was created (E5 in the decision log).

### API

```bash
python -m p2p.ml.serving_build    # fit the selected models before T -> models/serving_bundle.json
uvicorn api.main:app --reload     # docs at http://127.0.0.1:8000/docs
```

Or in a container (about 240 MB of packages: `requirements-api.txt` has no pandas, survival
library or torch; `tests/test_api_image.py` checks the serving code imports nothing else):

```bash
docker build -t p2p-api .
docker run -p 8000:8000 p2p-api
```

Live on Azure App Service (free F1 plan, Indonesia Central):
https://pakkaphon-p2p-payment-analytics.azurewebsites.net/docs. The free plan sleeps when idle,
so the first call after a pause takes about 30 seconds, and it stops for the rest of the day
once it has used its 60 CPU minutes. Deployed with `infra/deploy.ps1` (`infra/main.bicep`); to
call it, put that address in place of `http://127.0.0.1:8000` below.

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "landmark": "L1", "item_category": "3-way match, invoice before GR",
  "vendor": "vendorID_0120", "document_type": "Standard PO", "company": "companyID_0000",
  "spend_area": "Packaging", "value_eur": 950, "po_items": 3,
  "days_create_to_landmark": 12, "days_create_to_gr": 12, "days_open_today": 140
}'
```

The answer leads with `history`: P(paid within 30/60/90 days) and the median from the
vendor's own past items at that landmark (its category's when the vendor has fewer than 30),
the predictor that did best ([reports/vendor_baseline_folds.md](reports/vendor_baseline_folds.md)).
After it come the selected model's P(paid within 30/60/90 days of goods receipt), the median, an interval meant
to hold 80% of payments (null past day 90), P(slow), the alarm (null at L0, where the tuned
threshold is 1.0 and it can never fire), the three features that push
the prediction most (coefficient × distance from the train mean, the exact SHAP value of a
linear predictor), any worklist rule the "today" fields trigger, and notes on what the answer
could not use (a vendor with no history gets the average vendor). When `history` and the model
disagree, trust `history` for the payment time: it did better on the test at every landmark,
in ordering and on paid items ([reports/vendor_baseline.md](reports/vendor_baseline.md)); the model block
is kept for its reasons and its P(slow). The interval's levels are split-conformal
(Candès, Lei & Ren 2023): calibrated on items followed at least 90 days before T, for a model fit
before 2018-05-19 (the only way to have such items before T), and reused for the served fit before
T, so the test coverage in [reports/intervals.md](reports/intervals.md) belongs to that earlier
fit, not exactly to this one. Counted on the test items followed 90 days (POs created in the
first days after T), the 80% intervals held 0.80 of outcomes at L0 (6,418 items), 0.77 at L1
(1,613) and 0.81 at L2 (only 210), against 0.93 / 0.89 / 0.77 for the model's own 10-90% points.
About two in three L0 intervals are open above ("day X or later"). The alarm thresholds were likewise tuned on fold 2 and reused for the fit before T;
in fold 2, most train items had no vendor history yet (a label appears on the category's P75
day, 112 to 129 days after the order), which may be why the L0 threshold came out at 1.0. The API reads each vendor's history from one table
frozen at T, while the main test read it as of each item; scored the deployed way, the test C
drops by at most 0.002 and MAE-PO rises by at most 0.1 day
([reports/serving_test_gap.md](reports/serving_test_gap.md)). The models are the ones selected before the test (kept for the
reasons and the interval), and alarms are not recommended yet ([reports/terms_alarms.md](reports/terms_alarms.md)). Unknown fields,
NaN / infinity, values far outside the log (e.g. above 1 billion EUR) and facts that contradict the
landmark get a 422. A spend area, document type or company not seen in training counts as the
most common one, as rare ones do in training, and `notes` says so. The models were trained on
2018 data: a demonstration, not a production service; retrain before real use
([reports/drift.md](reports/drift.md)). The bundle is plain JSON (coefficients,
baselines, vendor history), so serving needs numpy, not a survival library;
`serving_build` refuses to write it unless it reproduces the fitted models on every train row
and requests built from train rows encode exactly as training did (`serving_parity.py`).

## Not done yet

- The Databricks Free Edition + MLflow version of the pipeline is planned but not started.
- The live API has no sign-in or rate limit: it is a free-tier demo, and heavy use stops it for
  the rest of the day (60 CPU minutes).

## Related work

- Earlier BPIC 2019 work reports a median of about 64 days (Weytjens & De Weerdt 2021), about
  77 days (ProcessLens dashboard) and 72–91 days for the first cycle (BPIC 2019 report by CKM).
  This repo reports 85 days for the main category, with open items censored and deleted items
  counted as never paid (Aalen-Johansen; 84 days with deletes censored);
  the finished-only median, as most earlier work measured it, is 77 days. Definitions differ
  (first payment vs case end, filters), so the numbers are a sanity check, not a ranking.
- Cost model of the alarms: Fahrenkrog-Petersen et al., "Fire Now, Fire Later" (KAIS 2022).
- Competing risks (deleted items): Fine & Gray (1999); van Geloven et al. (BMJ 2022).
- Conformal survival intervals: CiPOT (Qi et al., NeurIPS 2024).

## Data and licence

BPI Challenge 2019 by B.F. van Dongen, 4TU.ResearchData, CC BY 4.0
(https://data.4tu.nl/articles/dataset/BPI_Challenge_2019/12715853). Monetary values are scaled by
the data owner: read them as shares. The raw log (about 729 MB) is not in the repo.
