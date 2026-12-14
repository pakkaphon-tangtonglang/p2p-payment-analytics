-- 06_worklist_rules: deterministic worklist rules for a snapshot "today = as_of" (D-D1).
-- Inputs: tables core_events and cases built from the as-of view
--         (p2p.transform.cases.build_cases_as_of: items created before as_of, events before
--         as_of only, censored at as_of), run_params.observed_until = as_of, and thresholds
--         (item_category, p75_days, p90_days; a category without a row has no rule d).
-- Output: table worklist (case_id, rule_a, rule_b, rule_d), one row per case in the snapshot.
-- Spec: decision log D1, B4 · executable spec: tests/fixtures/golden_worklist.csv
-- Open at as_of = payment model, no payment CI (D-B11), not in deleted status.
-- Active GR/IR = not removed by a cancel inside the snapshot (D-B9 2.3).
-- Gaps compare whole seconds so that a boundary of exactly 7 days is exact; all strict (>).
--   a: before-GR, an active IR but no active GR, earliest active IR > 7 days ago
--   b: before-GR, earliest active IR before earliest active GR (same time = not before),
--      no Remove Payment Block at or after that GR, GR > 7 days ago
--   d: age > P90 of the category (after-GR: 180-day fallback is already in thresholds)

SET TimeZone = 'UTC';

CREATE OR REPLACE TABLE worklist AS
WITH
snapshot AS (
    SELECT EPOCH(run_params.observed_until) AS as_of_s
    FROM run_params
),

active AS (
    SELECT
        case_id,
        MIN(EPOCH(event_ts)) FILTER (
            WHERE activity = 'Record Goods Receipt' AND cancel_ord IS NULL
        ) AS gr_s,
        MIN(EPOCH(event_ts)) FILTER (
            WHERE activity = 'Record Invoice Receipt' AND cancel_ord IS NULL
        ) AS ir_s
    FROM core_events
    GROUP BY case_id
),

rpb_after_gr AS (
    SELECT DISTINCT active.case_id
    FROM active
    INNER JOIN core_events
        ON
            active.case_id = core_events.case_id
            AND core_events.activity = 'Remove Payment Block'
            AND EPOCH(core_events.event_ts) >= active.gr_s
),

open_items AS (
    SELECT
        cases.case_id,
        cases.item_category,
        EPOCH(cases.create_ts) AS create_s
    FROM cases
    WHERE
        cases.in_payment_model
        AND cases.event_observed = 0
        AND NOT cases.deleted_for_real
)

SELECT
    cases.case_id,
    COALESCE(
        open_items.item_category = '3-way match, invoice before GR'
        AND active.ir_s IS NOT NULL
        AND active.gr_s IS NULL
        AND snapshot.as_of_s - active.ir_s > 7 * 86400,
        FALSE
    ) AS rule_a,
    COALESCE(
        open_items.item_category = '3-way match, invoice before GR'
        AND active.gr_s IS NOT NULL
        AND active.ir_s < active.gr_s
        AND rpb_after_gr.case_id IS NULL
        AND snapshot.as_of_s - active.gr_s > 7 * 86400,
        FALSE
    ) AS rule_b,
    COALESCE(
        (snapshot.as_of_s - open_items.create_s) / 86400.0 > thresholds.p90_days, FALSE
    ) AS rule_d
FROM cases
CROSS JOIN snapshot
LEFT JOIN open_items ON cases.case_id = open_items.case_id
LEFT JOIN active ON cases.case_id = active.case_id
LEFT JOIN rpb_after_gr ON cases.case_id = rpb_after_gr.case_id
LEFT JOIN thresholds ON open_items.item_category = thresholds.item_category
ORDER BY cases.case_id;
