-- 02_cases: one row per PO item (case): payment outcome, deletes, landmarks, split.
-- Inputs: view raw_events (case_id, activity, event_seq, timestamp, item_category,
--         purchasing_document) and table run_params (split_cutoff TIMESTAMPTZ,
--         observed_until TIMESTAMPTZ: NULL = the log's own end; set = a view as of that moment,
--         where raw_events must already hold only what was known before it).
-- Outputs: table core_events (system events in order, cancels matched) and table cases.
-- Spec: decision log B1-B3, B6, B9 · executable spec: tests/fixtures/golden_*.csv
-- Time unit: t_days = seconds since the case's Create / 86400, UTC, not rounded (D-B9 2.1).

SET TimeZone = 'UTC';

CREATE OR REPLACE TABLE core_events AS
WITH
-- sort key (timestamp, file order) breaks ties (D-B9 2.6)
-- "Vendor creates ..." carries the supplier's document date: never used for time (D-B6)
ordered AS (
    SELECT
        raw_events.case_id,
        raw_events.activity,
        raw_events.timestamp AS event_ts,
        ROW_NUMBER() OVER (
            PARTITION BY raw_events.case_id
            ORDER BY raw_events.timestamp, raw_events.event_seq
        ) AS ord
    FROM raw_events
    WHERE raw_events.activity NOT LIKE 'Vendor creates%'
),

creates AS (
    SELECT
        case_id,
        MIN(event_ts) AS create_ts
    FROM ordered
    WHERE activity = 'Create Purchase Order Item'
    GROUP BY case_id
),

-- D-B9 2.3: a Cancel removes the most recent still-active record of the same kind;
-- a Cancel with nothing to remove is ignored (orphan). This is bracket matching:
-- walk the GR (or IR) rows in order, record = +1, cancel = -1, floored at 0.
--   stack_depth = running_sum - min(0, lowest running_sum so far)   (the floor at 0)
--   a cancel is an orphan when the stack_depth before it is 0
--   a record at stack_depth d is removed by the first later cancel that brings it to d - 1
--   (that first cancel always had stack_depth d >= 1 before it, so it is never an orphan)
gr_ir AS (
    SELECT
        case_id,
        ord,
        CASE
            WHEN activity IN ('Record Goods Receipt', 'Cancel Goods Receipt') THEN 'GR'
            ELSE 'IR'
        END AS kind,
        CASE WHEN activity LIKE 'Record %' THEN 1 ELSE -1 END AS step
    FROM ordered
    WHERE activity IN (
        'Record Goods Receipt', 'Cancel Goods Receipt',
        'Record Invoice Receipt', 'Cancel Invoice Receipt'
    )
),

walk AS (
    SELECT
        case_id,
        ord,
        kind,
        step,
        SUM(step) OVER (
            PARTITION BY case_id, kind ORDER BY ord
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) AS running_sum
    FROM gr_ir
),

floored AS (
    SELECT
        case_id,
        ord,
        kind,
        step,
        running_sum - LEAST(
            0,
            MIN(running_sum) OVER (
                PARTITION BY case_id, kind ORDER BY ord
                ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
            )
        ) AS stack_depth
    FROM walk
),

depths AS (
    SELECT
        case_id,
        ord,
        kind,
        step,
        stack_depth,
        COALESCE(
            LAG(stack_depth) OVER (PARTITION BY case_id, kind ORDER BY ord), 0
        ) AS depth_before
    FROM floored
),

matched AS (
    SELECT
        rec.case_id,
        rec.ord,
        MIN(can.ord) AS cancel_ord
    FROM depths AS rec
    INNER JOIN depths AS can
        ON
            rec.case_id = can.case_id
            AND rec.kind = can.kind
            AND rec.ord < can.ord
            AND can.step = -1
            AND rec.stack_depth - 1 = can.stack_depth
    WHERE rec.step = 1
    GROUP BY rec.case_id, rec.ord
),

timed AS (
    SELECT
        ordered.case_id,
        ordered.ord,
        ordered.activity,
        ordered.event_ts,
        matched.cancel_ord,  -- set on a GR/IR record that a later cancel removed
        (EPOCH(ordered.event_ts) - EPOCH(creates.create_ts)) / 86400.0 AS t_days,
        COALESCE(depths.step = -1 AND depths.depth_before = 0, FALSE) AS is_orphan_cancel
    FROM ordered
    LEFT JOIN creates ON ordered.case_id = creates.case_id
    LEFT JOIN matched
        ON ordered.case_id = matched.case_id AND ordered.ord = matched.ord
    LEFT JOIN depths
        ON ordered.case_id = depths.case_id AND ordered.ord = depths.ord
),

-- D-B11: a CI whose earlier IRs were all cancelled before it clears a reversed invoice;
-- it is not a payment. A CI with no IR at all before it stays a payment (D-B9 2.9).
reversal_clearings AS (
    SELECT
        ci.case_id,
        ci.ord
    FROM timed AS ci
    INNER JOIN timed AS ir
        ON
            ci.case_id = ir.case_id
            AND ci.t_days >= ir.t_days
            AND ir.activity = 'Record Invoice Receipt'
    WHERE ci.activity = 'Clear Invoice'
    GROUP BY ci.case_id, ci.ord
    HAVING BOOL_AND(ir.cancel_ord IS NOT NULL AND ir.cancel_ord < ci.ord)
)

SELECT
    timed.*,
    (
        timed.activity = 'Clear Invoice' AND reversal_clearings.ord IS NULL
    ) AS is_payment
FROM timed
LEFT JOIN reversal_clearings
    ON timed.case_id = reversal_clearings.case_id AND timed.ord = reversal_clearings.ord;


CREATE OR REPLACE TABLE cases AS
WITH
-- D-B6: censor date = last system event (core_events already excludes "Vendor creates").
-- run_params.observed_until (training view, glossary "วันตัด T") replaces it when set.
log_end AS (
    SELECT
        COALESCE(
            (SELECT run_params.observed_until FROM run_params), MAX(core_events.event_ts)
        ) AS log_end_ts
    FROM core_events
),

attributes AS (
    SELECT
        case_id,
        ANY_VALUE(item_category) AS item_category,
        ANY_VALUE(purchasing_document) AS purchasing_document
    FROM raw_events
    GROUP BY case_id
),

per_case AS (
    SELECT
        case_id,
        MIN(event_ts) FILTER (WHERE activity = 'Create Purchase Order Item') AS create_ts,
        -- prediction side: first GR / IR as it happened, cancels not netted (D-B9 2.3)
        MIN(t_days) FILTER (WHERE activity = 'Record Goods Receipt') AS first_gr_days,
        MIN(t_days) FILTER (WHERE activity = 'Record Invoice Receipt') AS first_ir_days,
        -- payments only: a reversal clearing is not a payment (D-B11)
        MIN(t_days) FILTER (WHERE is_payment) AS first_ci_days,
        COUNT(*) FILTER (WHERE is_payment) AS n_ci,
        -- hindsight side: first GR that no cancel ever removed (D-B9 2.10, consignment)
        MIN(t_days) FILTER (
            WHERE activity = 'Record Goods Receipt' AND cancel_ord IS NULL
        ) AS first_net_gr_days,
        MAX(ord) FILTER (WHERE activity = 'Delete Purchase Order Item') AS last_delete_ord,
        MAX(ord) FILTER (
            WHERE activity = 'Reactivate Purchase Order Item' OR is_payment
        ) AS last_undo_ord,
        MAX(t_days) FILTER (WHERE activity = 'Delete Purchase Order Item') AS last_delete_days
    FROM core_events
    GROUP BY case_id
),

-- delete status as of a moment: the latest Delete/Reactivate at or before it decides
delete_marks AS (
    SELECT
        case_id,
        ord,
        t_days,
        activity = 'Delete Purchase Order Item' AS is_delete
    FROM core_events
    WHERE activity IN ('Delete Purchase Order Item', 'Reactivate Purchase Order Item')
),

landmarks AS (
    SELECT
        per_case.case_id,
        COALESCE((
            SELECT delete_marks.is_delete
            FROM delete_marks
            WHERE
                delete_marks.case_id = per_case.case_id
                AND delete_marks.t_days <= per_case.first_gr_days
            ORDER BY delete_marks.ord DESC
            LIMIT 1
        ), FALSE) AS deleted_at_first_gr,
        COALESCE((
            SELECT delete_marks.is_delete
            FROM delete_marks
            WHERE
                delete_marks.case_id = per_case.case_id
                AND delete_marks.t_days <= per_case.first_ir_days
            ORDER BY delete_marks.ord DESC
            LIMIT 1
        ), FALSE) AS deleted_at_first_ir
    FROM per_case
),

facts AS (
    SELECT
        per_case.*,
        attributes.item_category,
        attributes.purchasing_document,
        attributes.item_category != 'Consignment' AS in_payment_model,
        (EPOCH(log_end.log_end_ts) - EPOCH(per_case.create_ts)) / 86400.0 AS log_end_days,
        -- D-B3 (rev. 1.4): deleted for real = last Delete with no Reactivate or CI after it
        COALESCE(
            per_case.last_delete_ord > COALESCE(per_case.last_undo_ord, 0), FALSE
        ) AS deleted_for_real,
        landmarks.deleted_at_first_gr,
        landmarks.deleted_at_first_ir,
        MIN(per_case.create_ts) OVER (
            PARTITION BY attributes.purchasing_document
        ) AS po_first_create_ts
    FROM per_case
    INNER JOIN attributes ON per_case.case_id = attributes.case_id
    INNER JOIN landmarks ON per_case.case_id = landmarks.case_id
    CROSS JOIN log_end
),

outcome AS (
    SELECT
        facts.case_id,
        facts.purchasing_document,
        facts.item_category,
        facts.create_ts,
        facts.log_end_days,
        facts.in_payment_model,
        facts.deleted_for_real,
        -- D-B1: first payment is the end point; consignment has no payment outcome (D-B2)
        facts.n_ci AS n_cycles,  -- D-B9 2.4 / D-B11: number of payment CIs, descriptive only
        CASE WHEN facts.in_payment_model THEN facts.first_ci_days END AS first_payment_days,
        CASE
            WHEN NOT facts.in_payment_model THEN NULL
            WHEN facts.first_ci_days IS NOT NULL THEN 1
            ELSE 0
        END AS event_observed,
        -- survival time: first CI, else the real delete (censor, D-B3), else log end (D-B6)
        CASE
            WHEN NOT facts.in_payment_model THEN NULL
            WHEN facts.first_ci_days IS NOT NULL THEN facts.first_ci_days
            WHEN facts.deleted_for_real THEN facts.last_delete_days
            ELSE facts.log_end_days
        END AS duration_days,
        facts.first_ci_days,
        facts.last_delete_days,
        -- complete case (glossary): CI >= 1; consignment: a GR that was not cancelled
        CASE
            WHEN facts.in_payment_model THEN facts.n_ci >= 1
            ELSE facts.first_net_gr_days IS NOT NULL
        END AS is_complete,
        -- D-B9 2.7: landmark set = at the first GR / IR as it happened: not paid yet (a CI at the
        -- same minute counts as paid), not deleted as of then, before the set's cutoff (log end).
        -- 2-way is never in L1; consignment is outside the payment model.
        COALESCE(
            facts.in_payment_model
            AND facts.item_category != '2-way match'
            AND facts.first_gr_days IS NOT NULL
            AND (facts.first_ci_days IS NULL OR facts.first_ci_days > facts.first_gr_days)
            AND NOT facts.deleted_at_first_gr
            AND facts.first_gr_days < facts.log_end_days,
            FALSE
        ) AS in_l1,
        COALESCE(
            facts.in_payment_model
            AND facts.first_ir_days IS NOT NULL
            AND (facts.first_ci_days IS NULL OR facts.first_ci_days > facts.first_ir_days)
            AND NOT facts.deleted_at_first_ir
            AND facts.first_ir_days < facts.log_end_days,
            FALSE
        ) AS in_l2,
        facts.first_gr_days,
        facts.first_ir_days,
        -- D-B2 / D-B9 2.10: consignment DA metric = Create -> first GR net of cancels;
        -- not received: censored at the real delete, else at log end
        CASE
            WHEN NOT facts.in_payment_model THEN facts.first_net_gr_days
        END AS consignment_gr_days,
        CASE
            WHEN facts.in_payment_model THEN NULL
            WHEN facts.first_net_gr_days IS NOT NULL THEN 1
            ELSE 0
        END AS consignment_event_observed,
        CASE
            WHEN facts.in_payment_model THEN NULL
            WHEN facts.first_net_gr_days IS NOT NULL THEN facts.first_net_gr_days
            WHEN facts.deleted_for_real THEN facts.last_delete_days
            ELSE facts.log_end_days
        END AS consignment_duration_days,
        -- D-B9 3.7: the whole PO goes where its first item's Create falls
        CASE
            WHEN facts.po_first_create_ts < run_params.split_cutoff THEN 'train'
            ELSE 'test'
        END AS split
    FROM facts
    CROSS JOIN run_params
)

SELECT
    outcome.*,
    CASE WHEN outcome.in_l1 THEN outcome.first_gr_days END AS l1_days,
    CASE WHEN outcome.in_l2 THEN outcome.first_ir_days END AS l2_days
FROM outcome
ORDER BY outcome.case_id;
