# The served bundle on the main test, as tested and as deployed

Same test rows and model as the main test, Uno C at the main test's tau (90; 60 at L2, where a category is followed less than 90 days) and MAE-PO clipped at day 90. The bundle reads medians on whole days, as the API does, so the *as tested* MAE-PO differs from reports/models.md by up to 0.12 day: compare the two rows of each landmark here, not across reports. *as tested*: the vendor's slow rate and GR lag norm as of each item, as the main test read them. *as deployed*: both from the bundle's table frozen at T, as the API reads them. Asked after the test (independent audit, 2026-12-14); it changes nothing served.

| landmark | model | vendor_inputs | n_test | tau | uno_c | mae_po |
|---|---|---|---|---|---|---|
| L0 | cox | as tested | 46698 | 90.000 | 0.797 | 14.518 |
| L0 | cox | as deployed | 46698 | 90.000 | 0.795 | 14.587 |
| L1 | loglogistic | as tested | 40754 | 90.000 | 0.777 | 15.306 |
| L1 | loglogistic | as deployed | 40754 | 90.000 | 0.776 | 15.350 |
| L2 | cox | as tested | 34987 | 60.000 | 0.794 | 14.903 |
| L2 | cox | as deployed | 34987 | 60.000 | 0.794 | 14.996 |
