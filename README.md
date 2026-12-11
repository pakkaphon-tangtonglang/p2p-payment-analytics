# Purchase-to-pay: where the time goes, and which invoices make this week's payment run

Process mining, survival models and a weekly payment-run classifier on the
[BPI Challenge 2019](https://doi.org/10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1)
event log (one company, 251,734 purchase-order items, 1.6 million events, 2018).
One-page memo for a non-technical reader: [docs/memo.md](docs/memo.md).

## สรุปภาษาไทย (อ่าน 2 นาที)

**โจทย์:** บริษัทหนึ่งสั่งซื้อของกว่า 2.5 แสนรายการในปี 2018 ฝ่ายบัญชีเจ้าหนี้ (AP) อยากรู้ว่า
เงินจ่ายช้าเพราะอะไร และควรตามใบไหนก่อน

**สิ่งที่พบ**
- **ใช้เวลาตั้งแต่สั่งซื้อจนจ่ายเงินครั้งแรกประมาณ 12 สัปดาห์:** ค่ามัธยฐาน 84 วัน ประมาณ 24%
  ของรายการ "ช้ากว่าปกติ" ส่วนการจับคู่เอกสาร (3-way match) ถูกต้อง 99.5% ปัญหาจึงอยู่ที่เวลา
  ไม่ใช่การควบคุม
- **ความช้ากระจุกตัว:** vendor แค่ 5 เจ้าคิดเป็น 51% ของรายการช้า และ 4 ใน 5 อยู่ในหมวด
  Packaging เวลาของ Packaging เสียไปที่ขั้น "ได้ใบแจ้งหนี้ → จ่ายเงิน" ถึง 76 วัน
  (Sales ใช้ 27 วัน) แปลว่าความช้าอยู่ในบริษัทเอง ไม่ได้อยู่ที่ vendor
- **บริษัทจ่ายเงินเป็นรอบทุกวันพฤหัส:** โมเดลที่ทายทุกวันพุธว่า "ใบไหนจะทันรอบนี้"
  ได้ AUC 0.93 เทียบกับ 0.81 ของตารางที่ดูแค่สถานะเอกสาร
- **โมเดล survival** เรียงลำดับว่ารายการไหนจะได้จ่ายก่อนได้ดี (C ≈ 0.78–0.80 เทียบกับ 0.51
  ของค่าเฉลี่ยรายหมวด) แต่ถ้าจะบอกเป็นวันจ่าย ช่วง 80% กว้างราว 6 สัปดาห์ จึงใช้บอก
  วันจ่ายที่แน่นอนไม่ได้
- **กฎเตือนที่ใช้อยู่ไม่คุ้ม:** ใน 4 รายการที่กฎเตือน มีแค่ประมาณ 1 รายการที่ช้าจริง
  ส่วนการเตือนด้วยโมเดลช่วยประหยัดเวลาพนักงานได้ตั้งแต่ขั้นรับของเป็นต้นไป

**ข้อจำกัด:** log ไม่มีวันครบกำหนดชำระ คำว่า "ช้า" จึงหมายถึงช้ากว่าปกติของหมวด ไม่ใช่
เลยกำหนดตามสัญญา ส่วนต้นทุนต่างๆ เป็นสมมติฐานและมีตาราง sensitivity ประกอบ

## What is in the repo

| Part | Where | Read first |
|---|---|---|
| Data pipeline: XES → Parquet → DuckDB SQL (cases, compliance, worklist rules) | `src/p2p/ingest`, `src/p2p/transform`, `sql/` | `sql/02_cases.sql` |
| Process analysis: variants, DFGs, throughput, deviations, rework, impact | `src/p2p/analysis` | [reports/da.md](reports/da.md) |
| Survival models at three landmarks (order, goods receipt, invoice) | `src/p2p/ml/landmark_models.py` | [reports/models.md](reports/models.md) |
| Cost-based alarms vs worklist rules | `src/p2p/ml/alarms.py`, `policy_extras.py` | [reports/alarms.md](reports/alarms.md), [reports/policy_extras.md](reports/policy_extras.md) |
| Conformal 80% intervals, drift / retraining | `intervals.py`, `drift.py` | [reports/intervals.md](reports/intervals.md), [reports/drift.md](reports/drift.md) |
| Weekly payment-run classifier | `src/p2p/ml/payment_runs.py` | [reports/payment_runs.md](reports/payment_runs.md) |
| Model-serving API (FastAPI) | `api/main.py`, `src/p2p/ml/serving.py` | below |
| Decisions (definitions locked before results) | [docs/decision-log.md](docs/decision-log.md) | |

## How the results were kept honest

- **Time split, not random.** Train = items created before 2018-10-11 (T), seen as of T. Model
  choice used two rolling folds before T. The test after T was scored once, after the choice
  was saved.
- **No look-ahead features.** Each landmark model only sees events at or before its landmark.
  Vendor history uses only what was known before each order. Tests check both.
- **Definitions before results.** "Slow", the selection rule (a model replaces Kaplan-Meier only
  when the bootstrap CI of its gain is above 0 in both folds) and the cost assumptions were
  written down before the models were fit ([docs/decision-log.md](docs/decision-log.md)).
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
python -m p2p.transform.run       # cases, labels, marts (DuckDB SQL)
python -m p2p.analysis.run        # reports/da.md
python -m p2p.ml.landmark_models_run && python -m p2p.ml.alarms_run   # models, alarms
python -m p2p.ml.payment_runs_run # weekly run classifier
```

The other reports have their own `python -m p2p.ml.<name>_run` (see each module's docstring).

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

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "landmark": "L1", "item_category": "3-way match, invoice before GR",
  "vendor": "vendorID_0120", "document_type": "Standard PO", "company": "companyID_0000",
  "spend_area": "Packaging", "value_eur": 950, "po_items": 3,
  "days_create_to_landmark": 12, "days_create_to_gr": 12, "days_open_today": 140
}'
```

The answer holds P(paid within 30/60/90 days of goods receipt), the median and an interval
meant to hold 80% of payments (null past day 90; on the test it held 75–83%,
[reports/intervals.md](reports/intervals.md)), P(slow), the alarm, the three features that
push the prediction most (coefficient × distance from the train mean, the exact SHAP value of
a linear predictor), any worklist rule the "today" fields trigger, and notes on what the
answer could not use (a vendor with no history gets the average vendor). Unknown fields,
NaN / infinity and facts that contradict the landmark get a 422. The models were trained on
2018 data: a demonstration, not a production service; retrain before real use
([reports/drift.md](reports/drift.md)). The bundle is plain JSON (coefficients,
baselines, vendor history), so serving needs numpy, not a survival library;
`serving_build` refuses to write it unless it reproduces the fitted models on every train row
and requests built from train rows encode exactly as training did (`serving_parity.py`).

## Related work

- Earlier BPIC 2019 work reports a median of about 64 days (Weytjens & De Weerdt 2021), about
  77 days (ProcessLens dashboard) and 72–91 days for the first cycle (BPIC 2019 report by CKM).
  This repo reports 84 days for the main category with open items counted by Kaplan-Meier;
  the finished-only median, as most earlier work measured it, is 77 days. Definitions differ
  (first payment vs case end, filters), so the numbers are a sanity check, not a ranking.
- Cost model of the alarms: Fahrenkrog-Petersen et al., "Fire Now, Fire Later" (KAIS 2022).
- Competing risks (deleted items): Fine & Gray (1999); van Geloven et al. (BMJ 2022).
- Conformal survival intervals: CiPOT (Qi et al., NeurIPS 2024).

## Data and licence

BPI Challenge 2019 by B.F. van Dongen, 4TU.ResearchData, CC BY 4.0
(https://data.4tu.nl/articles/dataset/BPI_Challenge_2019/12715853). Monetary values are scaled by
the data owner: read them as shares. The raw log (about 729 MB) is not in the repo.
