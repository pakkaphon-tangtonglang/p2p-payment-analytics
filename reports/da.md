# DA findings

Full log (Create 2018 to 2019-01-18). Built by `python -m p2p.analysis.run`; the same tables are the marts Power BI reads.

## 1. Variants (decision log B12)

`exact` = every activity in order, repeats kept (main). `collapsed` = a run of the same activity counted once (secondary). Without 'Vendor creates' (B6): with it the log has 11,973 exact variants, the number earlier work reports.

| definition | item_category | n_variants | n_cases | variants_for_80pct | singleton_variants |
|---|---|---|---|---|---|
| collapsed | 2-way match | 42 | 1,044 | 7 | 16 |
| collapsed | 3-way match, invoice after GR | 1,280 | 15,182 | 52 | 902 |
| collapsed | 3-way match, invoice before GR | 3,823 | 221,010 | 17 | 2,344 |
| collapsed | All | 4,939 | 251,734 | 20 | 3,145 |
| collapsed | Consignment | 157 | 14,498 | 3 | 70 |
| exact | 2-way match | 115 | 1,044 | 13 | 59 |
| exact | 3-way match, invoice after GR | 3,924 | 15,182 | 888 | 3,399 |
| exact | 3-way match, invoice before GR | 5,581 | 221,010 | 19 | 3,703 |
| exact | All | 9,472 | 251,734 | 24 | 7,104 |
| exact | Consignment | 281 | 14,498 | 5 | 164 |

Top 10 exact variants, whole log:

| variant_rank | n_cases | n_complete | case_share | cum_share | variant |
|---|---|---|---|---|---|
| 1 | 83,236 | 83,236 | 33.1% | 33.1% | Create Purchase Order Item > Record Goods Receipt > Record Invoice Receipt > Clear Invoice |
| 2 | 19,619 | 19,619 | 7.8% | 40.9% | Create Purchase Order Item > Record Goods Receipt > Record Invoice Receipt > Remove Payment Block > Clear Invoice |
| 3 | 14,168 | 14,168 | 5.6% | 46.5% | Create Purchase Order Item > Receive Order Confirmation > Record Goods Receipt > Record Invoice Receipt > Clear Invoice |
| 4 | 12,215 | 8,776 | 4.9% | 51.3% | Create Purchase Order Item > Record Goods Receipt |
| 5 | 11,696 | 11,696 | 4.6% | 56.0% | Create Purchase Requisition Item > Create Purchase Order Item > Record Goods Receipt > Record Invoice Receipt > Clear Invoice |
| 6 | 9,461 | 9,461 | 3.8% | 59.7% | Create Purchase Order Item > Record Invoice Receipt > Record Goods Receipt > Remove Payment Block > Clear Invoice |
| 7 | 7,456 | 0 | 3.0% | 62.7% | Create Purchase Order Item > Record Goods Receipt > Record Invoice Receipt |
| 8 | 6,303 | 0 | 2.5% | 65.2% | Create Purchase Requisition Item > Create Purchase Order Item > Record Goods Receipt > Record Invoice Receipt |
| 9 | 5,298 | 0 | 2.1% | 67.3% | Create Purchase Order Item > Delete Purchase Order Item |
| 10 | 4,248 | 4,248 | 1.7% | 69.0% | Create Purchase Order Item > Change Quantity > Record Goods Receipt > Record Invoice Receipt > Clear Invoice |

## 2. Directly-follows graphs (visual only)

Edges taken by >= 5% of the category's cases; label = share of cases · median wait in days.

### 3-way match, invoice before GR

```mermaid
flowchart LR
    Record_Invoice_Receipt["Record Invoice Receipt"] -->|57% · 37.2 d| Clear_Invoice["Clear Invoice"]
    Record_Goods_Receipt["Record Goods Receipt"] -->|82% · 10.2 d| Record_Invoice_Receipt["Record Invoice Receipt"]
    Create_Purchase_Order_Item["Create Purchase Order Item"] -->|65% · 9.1 d| Record_Goods_Receipt["Record Goods Receipt"]
    Remove_Payment_Block["Remove Payment Block"] -->|21% · 27.5 d| Clear_Invoice["Clear Invoice"]
    Record_Invoice_Receipt["Record Invoice Receipt"] -->|16% · 8.5 d| Remove_Payment_Block["Remove Payment Block"]
    Receive_Order_Confirmation["Receive Order Confirmation"] -->|13% · 5.8 d| Record_Goods_Receipt["Record Goods Receipt"]
    Create_Purchase_Order_Item["Create Purchase Order Item"] -->|5% · 8.2 d| Change_Quantity["Change Quantity"]
    Create_Purchase_Order_Item["Create Purchase Order Item"] -->|7% · 10.1 d| Record_Invoice_Receipt["Record Invoice Receipt"]
    Change_Quantity["Change Quantity"] -->|6% · 3.1 d| Record_Goods_Receipt["Record Goods Receipt"]
    Record_Invoice_Receipt["Record Invoice Receipt"] -->|8% · 1.2 d| Record_Goods_Receipt["Record Goods Receipt"]
    Record_Goods_Receipt["Record Goods Receipt"] -->|7% · 0.4 d| Remove_Payment_Block["Remove Payment Block"]
    Create_Purchase_Requisition_Item["Create Purchase Requisition Item"] -->|19% · 0.4 d| Create_Purchase_Order_Item["Create Purchase Order Item"]
    Create_Purchase_Order_Item["Create Purchase Order Item"] -->|14% · 0.1 d| Receive_Order_Confirmation["Receive Order Confirmation"]
```

### 3-way match, invoice after GR

```mermaid
flowchart LR
    Record_Goods_Receipt["Record Goods Receipt"] -->|56% · 22.3 d| Record_Invoice_Receipt["Record Invoice Receipt"]
    Record_Invoice_Receipt["Record Invoice Receipt"] -->|52% · 20.9 d| Clear_Invoice["Clear Invoice"]
    Create_Purchase_Order_Item["Create Purchase Order Item"] -->|71% · 5.8 d| Record_Goods_Receipt["Record Goods Receipt"]
    Record_Service_Entry_Sheet["Record Service Entry Sheet"] -->|15% · 7.8 d| Record_Invoice_Receipt["Record Invoice Receipt"]
    Remove_Payment_Block["Remove Payment Block"] -->|13% · 13.0 d| Clear_Invoice["Clear Invoice"]
    Record_Invoice_Receipt["Record Invoice Receipt"] -->|13% · 6.1 d| Remove_Payment_Block["Remove Payment Block"]
    Change_Price["Change Price"] -->|6% · 3.2 d| Record_Goods_Receipt["Record Goods Receipt"]
    Record_Service_Entry_Sheet["Record Service Entry Sheet"] -->|24% · 0.0 d| Record_Goods_Receipt["Record Goods Receipt"]
    Create_Purchase_Order_Item["Create Purchase Order Item"] -->|14% · 0.0 d| Record_Service_Entry_Sheet["Record Service Entry Sheet"]
    Record_Goods_Receipt["Record Goods Receipt"] -->|19% · 0.0 d| Record_Goods_Receipt["Record Goods Receipt"]
    Record_Goods_Receipt["Record Goods Receipt"] -->|34% · 0.0 d| Record_Service_Entry_Sheet["Record Service Entry Sheet"]
    Create_Purchase_Requisition_Item["Create Purchase Requisition Item"] -->|8% · 0.5 d| Create_Purchase_Order_Item["Create Purchase Order Item"]
    Record_Service_Entry_Sheet["Record Service Entry Sheet"] -->|25% · 0.0 d| Record_Service_Entry_Sheet["Record Service Entry Sheet"]
```

### 2-way match

```mermaid
flowchart LR
    Change_Approval_for_Purchase_Order["Change Approval for Purchase Order"] -->|43% · 8.8 d| Change_Approval_for_Purchase_Order["Change Approval for Purchase Order"]
    Change_Approval_for_Purchase_Order["Change Approval for Purchase Order"] -->|61% · 1.1 d| Record_Invoice_Receipt["Record Invoice Receipt"]
    Clear_Invoice["Clear Invoice"] -->|12% · 35.7 d| Change_Approval_for_Purchase_Order["Change Approval for Purchase Order"]
    Record_Invoice_Receipt["Record Invoice Receipt"] -->|8% · 22.3 d| Change_Approval_for_Purchase_Order["Change Approval for Purchase Order"]
    Change_Approval_for_Purchase_Order["Change Approval for Purchase Order"] -->|34% · 0.0 d| Create_Purchase_Order_Item["Create Purchase Order Item"]
    Record_Invoice_Receipt["Record Invoice Receipt"] -->|26% · 5.0 d| Clear_Invoice["Clear Invoice"]
    Create_Purchase_Order_Item["Create Purchase Order Item"] -->|94% · 0.0 d| Change_Approval_for_Purchase_Order["Change Approval for Purchase Order"]
```

### Consignment

```mermaid
flowchart LR
    Create_Purchase_Order_Item["Create Purchase Order Item"] -->|82% · 19.9 d| Record_Goods_Receipt["Record Goods Receipt"]
    Change_Quantity["Change Quantity"] -->|6% · 5.8 d| Record_Goods_Receipt["Record Goods Receipt"]
    Create_Purchase_Order_Item["Create Purchase Order Item"] -->|6% · 7.9 d| Change_Quantity["Change Quantity"]
    Record_Goods_Receipt["Record Goods Receipt"] -->|8% · 2.1 d| Record_Goods_Receipt["Record Goods Receipt"]
    Create_Purchase_Requisition_Item["Create Purchase Requisition Item"] -->|19% · 0.6 d| Create_Purchase_Order_Item["Create Purchase Order Item"]
```

## 3. Throughput (decision log B7)

Main number: days from Create to the first payment (B1); consignment: Create to the first goods receipt (B2). Open items are censored at the log end; a real delete (B3) is a competing event (the item can never be paid), so `median_days` and `p90_days` come from the Aalen-Johansen cumulative incidence: the first day the paid share reaches 50% / 90% (empty = never reached; `highest_incidence` = the share reached at the end). `km_*` treats deletes as censored (1 - Kaplan-Meier), which overstates the paid share and so gives shorter days. `done_only_*` uses finished items only, as most earlier work did: it is shorter because the slow items are still open.

| item_category | measure | n_cases | n_done | median_days | p90_days | highest_incidence | km_median_days | km_p90_days | km_lowest_survival | done_only_median_days | done_only_p90_days | share_not_done |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2-way match | Create -> first payment | 1,044 | 297 | not reached | not reached | 0.4 | not reached | not reached | 0.6 | 7.1 | 41.5 | 71.6% |
| 3-way match, invoice after GR | Create -> first payment | 15,182 | 9,662 | 93.6 | not reached | 0.8 | 92.8 | not reached | 0.2 | 77.6 | 119.2 | 36.4% |
| 3-way match, invoice before GR | Create -> first payment | 221,010 | 173,146 | 85.1 | 155.1 | 0.9 | 83.9 | 136.2 | 0.0 | 77.1 | 126.9 | 21.7% |
| Consignment | Create -> first GR | 14,498 | 13,399 | 20.9 | 57.7 | 1.0 | 20.9 | 53.0 | 0.0 | 20.0 | 46.1 | 7.6% |

Longest waits between consecutive steps, all categories (>= 100 cases per step pair), by median:

| from_activity | to_activity | n_cases | median_wait_days | p90_wait_days |
|---|---|---|---|---|
| Change Approval for Purchase Order | Block Purchase Order Item | 136 | 168.7 | 168.7 |
| Cancel Goods Receipt | Cancel Invoice Receipt | 797 | 88.6 | 182.6 |
| Clear Invoice | Cancel Invoice Receipt | 2,087 | 81.9 | 167.1 |
| Change Approval for Purchase Order | Change Quantity | 365 | 52.5 | 91.9 |
| Change Quantity | Clear Invoice | 159 | 51.0 | 93.3 |
| Change Approval for Purchase Order | Clear Invoice | 120 | 44.8 | 59.1 |
| Change Delivery Indicator | Clear Invoice | 268 | 41.2 | 77.2 |
| Record Goods Receipt | Cancel Invoice Receipt | 386 | 38.0 | 100.0 |
| Record Invoice Receipt | Clear Invoice | 133,417 | 36.0 | 91.0 |
| Clear Invoice | Change Approval for Purchase Order | 130 | 34.9 | 77.1 |

By total wait (where most of the waiting adds up):

| from_activity | to_activity | n_cases | median_wait_days | p90_wait_days | total_wait_days |
|---|---|---|---|---|---|
| Record Invoice Receipt | Clear Invoice | 133,417 | 36.0 | 91.0 | 5,944,341.9 |
| Record Goods Receipt | Record Invoice Receipt | 189,352 | 10.9 | 46.2 | 3,800,173.2 |
| Create Purchase Order Item | Record Goods Receipt | 166,451 | 10.0 | 31.3 | 2,441,931.0 |
| Remove Payment Block | Clear Invoice | 49,191 | 24.9 | 92.3 | 1,799,235.5 |
| Record Invoice Receipt | Remove Payment Block | 37,311 | 8.1 | 61.3 | 808,770.8 |
| Receive Order Confirmation | Record Goods Receipt | 28,790 | 5.9 | 19.9 | 251,237.9 |
| Create Purchase Order Item | Change Quantity | 13,274 | 8.2 | 49.7 | 238,063.8 |
| Create Purchase Order Item | Record Invoice Receipt | 14,490 | 10.1 | 28.1 | 197,917.5 |
| Clear Invoice | Cancel Invoice Receipt | 2,087 | 81.9 | 167.1 | 185,470.4 |
| Clear Invoice | Record Invoice Receipt | 3,342 | 3.9 | 131.7 | 128,706.3 |

Payment CIs per month by weekday (Europe/Amsterdam, decision log D2):

| payment_month | n_payments | thursday_share | friday_share |
|---|---|---|---|
| 2018-01 | 227 | 77.1% | 0.9% |
| 2018-02 | 2,813 | 97.4% | 0.1% |
| 2018-03 | 9,703 | 97.2% | 0.8% |
| 2018-04 | 15,102 | 96.6% | 1.4% |
| 2018-05 | 19,065 | 65.3% | 1.8% |
| 2018-06 | 19,603 | 96.7% | 2.0% |
| 2018-07 | 19,865 | 94.9% | 2.4% |
| 2018-08 | 21,579 | 96.6% | 2.2% |
| 2018-09 | 18,952 | 43.7% | 54.3% |
| 2018-10 | 19,177 | 52.4% | 46.0% |
| 2018-11 | 19,020 | 94.9% | 2.3% |
| 2018-12 | 9,073 | 12.1% | 83.0% |
| 2019-01 | 17,466 | 53.1% | 43.6% |

## 4. Deviations (decision log B5, B4, B10, D3)

Compliance is judged on complete items only (`complete_share` shows how many that is); `compliant_ckm_share` = the order-matched check of earlier work (B8), for comparison. Slow = still unpaid at the category P75 learned on the train view (thresholds below). Values are the data owner's scaled amounts: read them as shares only.

| item_category | n_cases | n_complete | complete_share | compliant_share | compliant_ckm_share | n_not_compliant | n_ci_without_ir | n_paid_while_deleted | n_stale_180 | n_slow_labelled | slow_share | value_eur | slow_value_share | not_compliant_value_share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2-way match | 1,044 | 297 | 28.4% | 100.0% | 100.0% | 0 | 0 | 0 | 225 | 0 | - | 13,213,158.0 | - | - |
| 3-way match, invoice after GR | 15,182 | 9,662 | 63.6% | 99.9% | 94.9% | 9 | 9 | 0 | 1,806 | 11,970 | 23.0% | 199,908,447.0 | 8.6% | 0.0% |
| 3-way match, invoice before GR | 221,010 | 173,146 | 78.3% | 99.5% | 97.1% | 949 | 399 | 4 | 3,621 | 181,498 | 23.9% | 783,697,142.0 | 26.5% | 0.5% |
| All | 251,734 | 196,504 | 78.1% | 99.5% | 97.2% | 958 | 408 | 4 | 5,652 | 193,468 | 23.9% | 996,818,747.0 | 22.8% | 0.4% |
| Consignment | 14,498 | 13,399 | 92.4% | 100.0% | 100.0% | 0 | 0 | 0 | 0 | 0 | - | 0.0 | - | - |

Thresholds (Kaplan-Meier on the view as of T):

| item_category | p75_days | p90_days |
|---|---|---|
| 3-way match, invoice after GR | 128.9 | 180.0 |
| 3-way match, invoice before GR | 112.1 | 134.1 |

## 5. Rework (decision log B13)

Rework event = Change Price, Change Quantity, Cancel Goods Receipt, Cancel Invoice Receipt, Cancel Subsequent Invoice. Pareto: fewest values holding >= 80% of the events.

| dimension | n_values | n_values_with_rework | n_rework | values_for_80pct |
|---|---|---|---|---|
| document_type | 3 | 3 | 44,555 | 1 |
| item_category | 4 | 4 | 44,555 | 1 |
| spend_area | 21 | 20 | 44,555 | 4 |
| vendor | 1,975 | 1,255 | 44,555 | 181 |

Top 10 by rework events: item_category

| dim_value | n_cases | n_rework | n_change_price | n_change_quantity | n_cancel | reworked_share | rework_per_100_cases | rework_share |
|---|---|---|---|---|---|---|---|---|
| 3-way match, invoice before GR | 221,010 | 38,910 | 11,139 | 19,114 | 8,657 | 13.2% | 17.6 | 87.3% |
| 3-way match, invoice after GR | 15,182 | 4,020 | 1,231 | 992 | 1,797 | 17.4% | 26.5 | 9.0% |
| Consignment | 14,498 | 1,604 | 42 | 1,343 | 219 | 9.2% | 11.1 | 3.6% |
| 2-way match | 1,044 | 21 | 11 | 0 | 10 | 1.8% | 2.0 | 0.0% |

Top 10 by rework events: document_type

| dim_value | n_cases | n_rework | n_change_price | n_change_quantity | n_cancel | reworked_share | rework_per_100_cases | rework_share |
|---|---|---|---|---|---|---|---|---|
| Standard PO | 248,755 | 43,503 | 12,009 | 21,446 | 10,048 | 13.2% | 17.5 | 97.6% |
| Framework order | 1,539 | 824 | 293 | 0 | 531 | 16.6% | 53.5 | 1.8% |
| EC Purchase order | 1,440 | 228 | 121 | 3 | 104 | 10.1% | 15.8 | 0.5% |

Top 10 by rework events: spend_area

| dim_value | n_cases | n_rework | n_change_price | n_change_quantity | n_cancel | reworked_share | rework_per_100_cases | rework_share |
|---|---|---|---|---|---|---|---|---|
| Packaging | 109,199 | 15,831 | 3,687 | 9,689 | 2,455 | 11.4% | 14.5 | 35.5% |
| Trading & End Products | 22,292 | 9,608 | 2,583 | 5,412 | 1,613 | 26.8% | 43.1 | 21.6% |
| Sales | 65,864 | 7,914 | 2,945 | 2,047 | 2,922 | 9.9% | 12.0 | 17.8% |
| Additives | 18,318 | 3,263 | 956 | 1,560 | 747 | 14.0% | 17.8 | 7.3% |
| Logistics | 5,242 | 1,567 | 289 | 53 | 1,225 | 12.3% | 29.9 | 3.5% |
| Latex & Monomers | 5,007 | 1,261 | 350 | 591 | 320 | 20.4% | 25.2 | 2.8% |
| (missing) | 3,289 | 1,090 | 273 | 678 | 139 | 25.3% | 33.1 | 2.4% |
| CAPEX & SOCS | 6,769 | 845 | 196 | 241 | 408 | 10.3% | 12.5 | 1.9% |
| Pigments & Colorants | 2,593 | 643 | 155 | 365 | 123 | 19.0% | 24.8 | 1.4% |
| Specialty Resins | 2,406 | 605 | 186 | 260 | 159 | 20.4% | 25.1 | 1.4% |

Top 10 by rework events: vendor

| dim_value | n_cases | n_rework | n_change_price | n_change_quantity | n_cancel | reworked_share | rework_per_100_cases | rework_share |
|---|---|---|---|---|---|---|---|---|
| vendorID_0197 | 3,055 | 3,298 | 1,450 | 1,745 | 103 | 69.7% | 108.0 | 7.4% |
| vendorID_0136 | 14,471 | 2,133 | 411 | 1,336 | 386 | 12.2% | 14.7 | 4.8% |
| vendorID_0120 | 13,564 | 1,160 | 129 | 854 | 177 | 7.2% | 8.6 | 2.6% |
| vendorID_0236 | 3,419 | 1,032 | 756 | 20 | 256 | 27.6% | 30.2 | 2.3% |
| vendorID_0316 | 707 | 1,020 | 54 | 955 | 11 | 87.1% | 144.3 | 2.3% |
| vendorID_0176 | 693 | 993 | 325 | 630 | 38 | 71.4% | 143.3 | 2.2% |
| vendorID_0673 | 418 | 882 | 21 | 842 | 19 | 74.9% | 211.0 | 2.0% |
| vendorID_0106 | 7,231 | 744 | 72 | 577 | 95 | 8.7% | 10.3 | 1.7% |
| vendorID_0182 | 7,250 | 726 | 170 | 403 | 153 | 8.5% | 10.0 | 1.6% |
| vendorID_0246 | 3,182 | 721 | 167 | 19 | 535 | 10.4% | 22.7 | 1.6% |

## 6. Impact (assumptions, not measurements)

Invoices = 'Record Invoice Receipt' events as recorded (cancelled ones were processed too) x APQC cost per invoice (Western, external; US dollars). Rework = rework events x assumed minutes x labour rate (decision log D4). low/base/high move every assumption the same way: a range, not a confidence interval.

| scenario | n_invoices | invoice_cost_usd | n_rework_events | rework_hours | rework_cost_eur | rework_cost_thb |
|---|---|---|---|---|---|---|
| low | 228,760 | 473,533.2 | 44,555 | 3,712.9 | 66,832.5 | 445,550.0 |
| base | 228,760 | 1,372,560.0 | 44,555 | 7,425.8 | 200,497.5 | 1,336,650.0 |
| high | 228,760 | 2,287,600.0 | 44,555 | 14,851.7 | 668,325.0 | 3,564,400.0 |

Share of (scaled) value in items that were slow: 22.8%; in complete items that were not compliant: 0.4%.
