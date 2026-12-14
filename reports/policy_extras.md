# Alarm costs: what the decision depends on, and where the slow items are

Fold 3 items (report only, B4), the C6 models (L0: cox, L1: aft, L2: cox), the same eligible items and rule hits as reports/alarms.md.

## 1. Cost inputs the business has to supply

Every number below is an assumption until someone in purchasing or accounts payable gives a real value. The tables show which answers change the decision.

- Minutes for one check of an item (base 10, D5).
- Cost of one slow item in minutes (base 30, D6), and whether part of it grows with the item's value (late fee, lost early-payment discount).
- Share of slow outcomes a check prevents (base 0.5, D7).
- Extra cost of checking an item that was going to be on time (base 0).

### Rules alone pay from this slow cost (check 10 min, effectiveness 0.5)

| landmark | rules_precision | rules_pay_from_slow_minutes |
|---|---|---|
| L0 | 0.268 | 74.571 |
| L1 | 0.251 | 79.839 |
| L2 | 0.268 | 74.571 |

### Cheapest policy per slow cost (check 10 minutes)

Model threshold = q* of each cell; ties go to the simpler policy.

| landmark | slow_minutes | eff 0.25 | eff 0.5 | eff 0.75 |
|---|---|---|---|---|
| L0 | 10.000 | none | none | none |
| L0 | 20.000 | none | none | model + rules |
| L0 | 30.000 | none | model + rules | model + rules |
| L0 | 45.000 | none | model + rules | model + rules |
| L0 | 60.000 | model + rules | model + rules | model + rules |
| L0 | 90.000 | model + rules | model + rules | model + rules |
| L0 | 120.000 | model + rules | model + rules | model + rules |
| L0 | 180.000 | model + rules | model + rules | model + rules |
| L0 | 300.000 | model + rules | model + rules | model + rules |
| L1 | 10.000 | none | none | none |
| L1 | 20.000 | none | none | model + rules |
| L1 | 30.000 | none | model + rules | model + rules |
| L1 | 45.000 | none | model + rules | model + rules |
| L1 | 60.000 | model + rules | model + rules | model + rules |
| L1 | 90.000 | model + rules | model + rules | model + rules |
| L1 | 120.000 | model + rules | model + rules | model + rules |
| L1 | 180.000 | model + rules | model + rules | model + rules |
| L1 | 300.000 | model + rules | model + rules | model + rules |
| L2 | 10.000 | none | none | none |
| L2 | 20.000 | none | none | model + rules |
| L2 | 30.000 | none | model + rules | model + rules |
| L2 | 45.000 | none | model + rules | model + rules |
| L2 | 60.000 | model + rules | model + rules | model + rules |
| L2 | 90.000 | model + rules | model + rules | model + rules |
| L2 | 120.000 | model + rules | model + rules | model + rules |
| L2 | 180.000 | model + rules | model + rules | model + rules |
| L2 | 300.000 | model + rules | model + rules | model + rules |

Full map (check 5/10/20 minutes): reports/policy_extras_map.parquet.

## 2. Value-weighted slow cost

Scenario: a slow item also loses `rate` of its value (rates 0.0%, 0.5%, 1.0%, 2.0%; replace them with the real payment terms). The value-aware policy alarms item i when P(slow) > (a + c) / (e S_i + c), so expensive items are checked at a lower probability. Every policy is priced with the value-weighted cost. `saving_vs_rules` in minutes.

| landmark | model | rate | policy | n_interventions | n_slow_caught | value_caught_eur | minutes | eur | saving_vs_rules |
|---|---|---|---|---|---|---|---|---|---|
| L0 | cox | 0.000 | rules only | 522 | 140 | 782249.000 | 343860.000 | 154737.000 | 0.000 |
| L0 | cox | 0.000 | model + rules (flat q*) | 7721 | 6030 | 21628140.000 | 327500.000 | 147375.000 | 16360.000 |
| L0 | cox | 0.000 | model + rules (value-aware q*) | 7721 | 6030 | 21628140.000 | 327500.000 | 147375.000 | 16360.000 |
| L0 | cox | 0.005 | rules only | 522 | 140 | 782249.000 | 750577.939 | 337760.073 | 0.000 |
| L0 | cox | 0.005 | model + rules (flat q*) | 7721 | 6030 | 21628140.000 | 618407.433 | 278283.345 | 132170.506 |
| L0 | cox | 0.005 | model + rules (value-aware q*) | 11844 | 7724 | 33259800.000 | 569607.100 | 256323.195 | 180970.839 |
| L0 | cox | 0.010 | rules only | 522 | 140 | 782249.000 | 1157295.878 | 520783.145 | 0.000 |
| L0 | cox | 0.010 | model + rules (flat q*) | 7721 | 6030 | 21628140.000 | 909314.867 | 409191.690 | 247981.011 |
| L0 | cox | 0.010 | model + rules (value-aware q*) | 14022 | 8254 | 34515026.000 | 795777.244 | 358099.760 | 361518.633 |
| L0 | cox | 0.020 | rules only | 522 | 140 | 782249.000 | 1970731.756 | 886829.290 | 0.000 |
| L0 | cox | 0.020 | model + rules (flat q*) | 7721 | 6030 | 21628140.000 | 1491129.733 | 671008.380 | 479602.022 |
| L0 | cox | 0.020 | model + rules (value-aware q*) | 16325 | 8790 | 35458209.000 | 1228434.867 | 552795.690 | 742296.889 |
| L1 | aft | 0.000 | rules only | 495 | 124 | 762996.000 | 307050.000 | 138172.500 | 0.000 |
| L1 | aft | 0.000 | model + rules (flat q*) | 5382 | 4508 | 18068221.000 | 290160.000 | 130572.000 | 16890.000 |
| L1 | aft | 0.000 | model + rules (value-aware q*) | 5382 | 4508 | 18068221.000 | 290160.000 | 130572.000 | 16890.000 |
| L1 | aft | 0.005 | rules only | 495 | 124 | 762996.000 | 649720.067 | 292374.030 | 0.000 |
| L1 | aft | 0.005 | model + rules (flat q*) | 5382 | 4508 | 18068221.000 | 536689.928 | 241510.467 | 113030.139 |
| L1 | aft | 0.005 | model + rules (value-aware q*) | 9766 | 6295 | 28184147.000 | 497525.339 | 223886.402 | 152194.728 |
| L1 | aft | 0.010 | rules only | 495 | 124 | 762996.000 | 992390.133 | 446575.560 | 0.000 |
| L1 | aft | 0.010 | model + rules (flat q*) | 5382 | 4508 | 18068221.000 | 783219.856 | 352448.935 | 209170.278 |
| L1 | aft | 0.010 | model + rules (value-aware q*) | 12237 | 6955 | 29258205.000 | 690731.700 | 310829.265 | 301658.433 |
| L1 | aft | 0.020 | rules only | 495 | 124 | 762996.000 | 1677730.267 | 754978.620 | 0.000 |
| L1 | aft | 0.020 | model + rules (flat q*) | 5382 | 4508 | 18068221.000 | 1276279.711 | 574325.870 | 401450.556 |
| L1 | aft | 0.020 | model + rules (value-aware q*) | 15405 | 7776 | 30054352.000 | 1061131.244 | 477509.060 | 616599.022 |
| L2 | cox | 0.000 | rules only | 522 | 140 | 782249.000 | 244560.000 | 110052.000 | 0.000 |
| L2 | cox | 0.000 | model + rules (flat q*) | 4670 | 3660 | 12761494.000 | 233240.000 | 104958.000 | 11320.000 |
| L2 | cox | 0.000 | model + rules (value-aware q*) | 4670 | 3660 | 12761494.000 | 233240.000 | 104958.000 | 11320.000 |
| L2 | cox | 0.005 | rules only | 522 | 140 | 782249.000 | 481966.061 | 216884.728 | 0.000 |
| L2 | cox | 0.005 | model + rules (flat q*) | 4670 | 3660 | 12761494.000 | 404094.700 | 181842.615 | 77871.361 |
| L2 | cox | 0.005 | model + rules (value-aware q*) | 8070 | 4888 | 19196758.000 | 383923.233 | 172765.455 | 98042.828 |
| L2 | cox | 0.010 | rules only | 522 | 140 | 782249.000 | 719372.122 | 323717.455 | 0.000 |
| L2 | cox | 0.010 | model + rules (flat q*) | 4670 | 3660 | 12761494.000 | 574949.400 | 258727.230 | 144422.722 |
| L2 | cox | 0.010 | model + rules (value-aware q*) | 9824 | 5467 | 19920066.000 | 519844.711 | 233930.120 | 199527.411 |
| L2 | cox | 0.020 | rules only | 522 | 140 | 782249.000 | 1194184.244 | 537382.910 | 0.000 |
| L2 | cox | 0.020 | model + rules (flat q*) | 4670 | 3660 | 12761494.000 | 916658.800 | 412496.460 | 277525.444 |
| L2 | cox | 0.020 | model + rules (value-aware q*) | 11993 | 6078 | 20506869.000 | 781499.356 | 351674.710 | 412684.889 |

## 3. Vendors

11358 slow items from 1005 vendors (L0, fold 3).

### Concentration in the same period (descriptive: vendors ranked on fold 3 itself)

| vendors | share_of_vendors | items | slow_items | share_of_slow |
|---|---|---|---|---|
| 5 | 0.005 | 7269 | 5784 | 0.509 |
| 10 | 0.010 | 10955 | 6914 | 0.609 |
| 20 | 0.020 | 13431 | 7969 | 0.702 |
| 50 | 0.050 | 17286 | 9312 | 0.820 |
| 100 | 0.100 | 22748 | 10212 | 0.899 |

### The five vendors with the most slow items (their usual spend area, own slow share)

| vendor | spend_area | items | slow_items | slow_share |
|---|---|---|---|---|
| vendorID_0136 | Packaging | 2130 | 2000 | 0.939 |
| vendorID_0120 | Packaging | 2153 | 1466 | 0.681 |
| vendorID_0197 | Trading & End Products | 883 | 883 | 1.000 |
| vendorID_0103 | Packaging | 1214 | 871 | 0.717 |
| vendorID_0182 | Packaging | 889 | 564 | 0.634 |

### Do the slowest vendors stay slow? (ranked before the fold cutoff, counted after)

`breakeven_minutes_per_vendor` = e * S * slow items after / k: one action for a vendor's items (a review of its payment terms or of how its invoices are handled) pays if it costs less than this per vendor, assuming it prevents the same share of slow items as an item check.

| top_k_before | vendors_active_after | items_after | slow_items_after | share_of_slow_after | slow_share_after | breakeven_minutes_per_vendor |
|---|---|---|---|---|---|---|
| 5 | 5 | 7269 | 5784 | 0.509 | 0.796 | 17352.000 |
| 10 | 10 | 7940 | 6136 | 0.540 | 0.773 | 9204.000 |
| 20 | 20 | 10115 | 6766 | 0.596 | 0.669 | 5074.500 |
| 50 | 48 | 17103 | 8547 | 0.753 | 0.500 | 2564.100 |
| 100 | 95 | 21963 | 9298 | 0.819 | 0.423 | 1394.700 |

### Where the time goes (median days per stage, fold-3 items, largest spend areas)

Read this before choosing the action. If the slow vendors lose their time between the invoice receipt and the payment, the delay sits inside the company (payment terms, invoice blocks, payment runs), and talking to the vendor will not help. The log has no due dates, so long contractual terms cannot be told apart from a slow process: ask accounts payable.

| spend_area | items | create_to_gr | gr_to_ir | ir_to_payment |
|---|---|---|---|---|
| Packaging | 15917 | 14.035 | 7.019 | 76.375 |
| Sales | 10250 | 5.252 | 18.863 | 27.762 |
| Trading & End Products | 3627 | 6.374 | 22.797 | 24.007 |
| Additives | 2353 | 16.960 | 22.177 | 46.569 |
| CAPEX & SOCS | 1020 | 4.079 | 3.840 | 20.099 |
| Logistics | 641 | 0.000 | 24.643 | 36.967 |
