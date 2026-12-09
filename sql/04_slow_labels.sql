-- 04_slow_labels: "slower than typical" at P75 and the urgent level at P90 (D-B4, D-B9 2.5).
-- Inputs: tables cases, core_events (sql/02_cases.sql) and thresholds (item_category, p75_days,
--         p90_days), learned with Kaplan-Meier on the training period. A category without a
--         row (threshold not reached, or consignment) gets no label.
-- Output: table case_slow (case_id, slow_p75, urgent_p90).
-- Decided at the threshold day t: paid at or before t -> FALSE (even if the case was still
-- younger than t at log end); else deleted as of t -> NULL; else t after log end -> NULL;
-- else TRUE (paid or deleted after t still counts as slow).

SET TimeZone = 'UTC';

CREATE OR REPLACE TABLE case_slow AS
WITH
delete_marks AS (
    SELECT
        case_id,
        ord,
        t_days,
        activity = 'Delete Purchase Order Item' AS is_delete
    FROM core_events
    WHERE activity IN ('Delete Purchase Order Item', 'Reactivate Purchase Order Item')
),

targets AS (
    SELECT
        cases.case_id,
        cases.first_ci_days,
        cases.log_end_days,
        thresholds.p75_days,
        thresholds.p90_days
    FROM cases
    LEFT JOIN thresholds ON cases.item_category = thresholds.item_category
    WHERE cases.in_payment_model
),

with_delete_status AS (
    SELECT
        targets.*,
        COALESCE((
            SELECT delete_marks.is_delete
            FROM delete_marks
            WHERE
                delete_marks.case_id = targets.case_id
                AND delete_marks.t_days <= targets.p75_days
            ORDER BY delete_marks.ord DESC
            LIMIT 1
        ), FALSE) AS deleted_at_p75,
        COALESCE((
            SELECT delete_marks.is_delete
            FROM delete_marks
            WHERE
                delete_marks.case_id = targets.case_id
                AND delete_marks.t_days <= targets.p90_days
            ORDER BY delete_marks.ord DESC
            LIMIT 1
        ), FALSE) AS deleted_at_p90
    FROM targets
)

SELECT
    cases.case_id,
    CASE
        WHEN with_delete_status.p75_days IS NULL THEN NULL
        WHEN with_delete_status.first_ci_days <= with_delete_status.p75_days THEN FALSE
        WHEN with_delete_status.deleted_at_p75 THEN NULL
        WHEN with_delete_status.p75_days > with_delete_status.log_end_days THEN NULL
        ELSE TRUE
    END AS slow_p75,
    CASE
        WHEN with_delete_status.p90_days IS NULL THEN NULL
        WHEN with_delete_status.first_ci_days <= with_delete_status.p90_days THEN FALSE
        WHEN with_delete_status.deleted_at_p90 THEN NULL
        WHEN with_delete_status.p90_days > with_delete_status.log_end_days THEN NULL
        ELSE TRUE
    END AS urgent_p90
FROM cases
LEFT JOIN with_delete_status ON cases.case_id = with_delete_status.case_id
ORDER BY cases.case_id;
