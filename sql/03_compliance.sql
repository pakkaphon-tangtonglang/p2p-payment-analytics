-- 03_compliance: does every payment follow the required order of its category? (D-B5, D-B9)
-- Inputs: tables core_events and cases (sql/02_cases.sql).
-- Output: table case_compliance (case_id, compliant, compliant_ckm, ci_without_ir,
--         cancel_without_target).
-- Primary check (hindsight, D-B5 rev. 2.2): every CI must have the category's order before it,
-- using the GR/IR records still active at that CI (a cancel ordered before the CI removes its
-- record, D-B9 2.3). Equal times pass. Only complete cases are judged; others get NULL.
-- Supplementary CKM check (D-B8): k-th GR, k-th IR, k-th CI as recorded (cancels not netted).

SET TimeZone = 'UTC';

CREATE OR REPLACE TABLE case_compliance AS
WITH
records AS (
    SELECT
        case_id,
        ord,
        t_days,
        cancel_ord,
        CASE activity WHEN 'Record Goods Receipt' THEN 'GR' ELSE 'IR' END AS kind
    FROM core_events
    WHERE activity IN ('Record Goods Receipt', 'Record Invoice Receipt')
),

-- primary check judges payments only (D-B11: a reversal clearing is not a payment)
payments AS (
    SELECT
        case_id,
        ord AS ci_ord,
        t_days AS ci_days
    FROM core_events
    WHERE is_payment
),

-- CKM (supplementary) uses every CI row as recorded
all_clearings AS (
    SELECT
        case_id,
        ord AS ci_ord,
        t_days AS ci_days
    FROM core_events
    WHERE activity = 'Clear Invoice'
),

unblocks AS (
    SELECT
        case_id,
        t_days AS rpb_days
    FROM core_events
    WHERE activity = 'Remove Payment Block'
),

-- GR/IR records active at each CI: recorded at or before it, not removed before it
active AS (
    SELECT
        payments.case_id,
        payments.ci_ord,
        records.kind,
        records.t_days
    FROM payments
    INNER JOIN records
        ON
            payments.case_id = records.case_id
            AND payments.ci_days >= records.t_days
            AND (records.cancel_ord IS NULL OR payments.ci_ord < records.cancel_ord)
),

-- after-GR order: an active GR, then an active IR, before the CI
gr_then_ir AS (
    SELECT DISTINCT
        gr.case_id,
        gr.ci_ord
    FROM active AS gr
    INNER JOIN active AS ir
        ON
            gr.case_id = ir.case_id
            AND gr.ci_ord = ir.ci_ord
            AND gr.t_days <= ir.t_days
    WHERE gr.kind = 'GR' AND ir.kind = 'IR'
),

-- before-GR alternative: an active GR, then Remove Payment Block, before the CI
gr_then_unblock AS (
    SELECT DISTINCT
        active.case_id,
        active.ci_ord
    FROM active
    INNER JOIN payments
        ON active.case_id = payments.case_id AND active.ci_ord = payments.ci_ord
    INNER JOIN unblocks
        ON
            active.case_id = unblocks.case_id
            AND active.t_days <= unblocks.rpb_days
            AND payments.ci_days >= unblocks.rpb_days
    WHERE active.kind = 'GR'
),

active_ir AS (
    SELECT DISTINCT
        case_id,
        ci_ord
    FROM active
    WHERE kind = 'IR'
),

-- D-B9 2.9: an IR recorded (as in the log) at or before the CI
recorded_ir AS (
    SELECT DISTINCT
        payments.case_id,
        payments.ci_ord
    FROM payments
    INNER JOIN records
        ON
            payments.case_id = records.case_id
            AND records.kind = 'IR'
            AND payments.ci_days >= records.t_days
),

payment_checks AS (
    SELECT
        payments.case_id,
        recorded_ir.ci_ord IS NULL AS without_ir,
        CASE cases.item_category
            WHEN '3-way match, invoice after GR' THEN gr_then_ir.ci_ord IS NOT NULL
            WHEN '3-way match, invoice before GR'
                THEN
                    gr_then_ir.ci_ord IS NOT NULL
                    OR (active_ir.ci_ord IS NOT NULL AND gr_then_unblock.ci_ord IS NOT NULL)
            WHEN '2-way match' THEN active_ir.ci_ord IS NOT NULL
            ELSE FALSE
        END AS passed
    FROM payments
    INNER JOIN cases ON payments.case_id = cases.case_id
    LEFT JOIN gr_then_ir
        ON payments.case_id = gr_then_ir.case_id AND payments.ci_ord = gr_then_ir.ci_ord
    LEFT JOIN gr_then_unblock
        ON
            payments.case_id = gr_then_unblock.case_id
            AND payments.ci_ord = gr_then_unblock.ci_ord
    LEFT JOIN active_ir
        ON payments.case_id = active_ir.case_id AND payments.ci_ord = active_ir.ci_ord
    LEFT JOIN recorded_ir
        ON payments.case_id = recorded_ir.case_id AND payments.ci_ord = recorded_ir.ci_ord
),

primary_result AS (
    SELECT
        case_id,
        BOOL_AND(passed) AS all_passed,
        BOOL_OR(without_ir) AS any_without_ir
    FROM payment_checks
    GROUP BY case_id
),

-- CKM: number GR, IR and CI rows as recorded and compare the k-th of each
numbered AS (
    SELECT
        case_id,
        kind,
        t_days,
        ROW_NUMBER() OVER (PARTITION BY case_id, kind ORDER BY ord) AS k
    FROM records
),

numbered_payments AS (
    SELECT
        case_id,
        ci_days,
        ROW_NUMBER() OVER (PARTITION BY case_id ORDER BY ci_ord) AS k
    FROM all_clearings
),

cycles AS (
    SELECT
        numbered_payments.case_id,
        numbered_payments.ci_days,
        gr.t_days AS gr_days,
        ir.t_days AS ir_days
    FROM numbered_payments
    LEFT JOIN numbered AS gr
        ON
            numbered_payments.case_id = gr.case_id
            AND numbered_payments.k = gr.k
            AND gr.kind = 'GR'
    LEFT JOIN numbered AS ir
        ON
            numbered_payments.case_id = ir.case_id
            AND numbered_payments.k = ir.k
            AND ir.kind = 'IR'
),

cycle_checks AS (
    SELECT
        cycles.case_id,
        COALESCE(
            CASE cases.item_category
                WHEN '3-way match, invoice after GR'
                    THEN cycles.gr_days <= cycles.ir_days AND cycles.ir_days <= cycles.ci_days
                WHEN '3-way match, invoice before GR'
                    THEN
                        (cycles.gr_days <= cycles.ir_days AND cycles.ir_days <= cycles.ci_days)
                        OR (
                            cycles.ir_days <= cycles.ci_days
                            AND EXISTS (
                                SELECT 1
                                FROM unblocks
                                WHERE
                                    unblocks.case_id = cycles.case_id
                                    AND unblocks.rpb_days >= cycles.gr_days
                                    AND unblocks.rpb_days <= cycles.ci_days
                            )
                        )
                WHEN '2-way match' THEN cycles.ir_days <= cycles.ci_days
                ELSE FALSE
            END,
            FALSE  -- a missing k-th GR or IR fails
        ) AS passed
    FROM cycles
    INNER JOIN cases ON cycles.case_id = cases.case_id
),

ckm_result AS (
    SELECT
        case_id,
        BOOL_AND(passed) AS all_passed
    FROM cycle_checks
    GROUP BY case_id
),

per_case AS (
    SELECT
        case_id,
        BOOL_OR(is_orphan_cancel) AS any_orphan_cancel,
        COUNT(*) FILTER (
            WHERE activity IN ('Record Invoice Receipt', 'Clear Invoice')
        ) AS n_ir_or_ci
    FROM core_events
    GROUP BY case_id
)

SELECT
    cases.case_id,
    CASE
        WHEN NOT cases.is_complete THEN NULL
        -- consignment (D-B5): a GR and no IR/CI
        WHEN NOT cases.in_payment_model THEN per_case.n_ir_or_ci = 0
        ELSE COALESCE(primary_result.all_passed, FALSE)
    END AS compliant,
    CASE
        WHEN NOT cases.is_complete THEN NULL
        WHEN NOT cases.in_payment_model THEN per_case.n_ir_or_ci = 0
        ELSE COALESCE(ckm_result.all_passed, FALSE)
    END AS compliant_ckm,
    COALESCE(primary_result.any_without_ir, FALSE) AS ci_without_ir,
    COALESCE(per_case.any_orphan_cancel, FALSE) AS cancel_without_target
FROM cases
LEFT JOIN primary_result ON cases.case_id = primary_result.case_id
LEFT JOIN ckm_result ON cases.case_id = ckm_result.case_id
LEFT JOIN per_case ON cases.case_id = per_case.case_id
ORDER BY cases.case_id;
