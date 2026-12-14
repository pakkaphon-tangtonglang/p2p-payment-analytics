-- 05_case_flags: descriptive DA flags per case (not model outcomes).
-- Inputs: tables core_events and cases (sql/02_cases.sql).
-- Output: table case_flags (case_id, paid_while_deleted, stale_180).
-- Spec: decision log D3, B10 · executable spec: tests/fixtures/golden_*.csv
--   paid_while_deleted (D-D3): a payment CI (D-B11) while the item was in deleted status, i.e. the
--     latest Delete/Reactivate before that CI in (timestamp, file order) is a Delete.
--   stale_180 (D-B10): open at the censor date (no payment, not deleted for real) and older than
--     180 days, strictly; consignment = NULL (no payment outcome, D-B2).

SET TimeZone = 'UTC';

CREATE OR REPLACE TABLE case_flags AS
WITH
delete_marks AS (
    SELECT
        case_id,
        ord,
        activity = 'Delete Purchase Order Item' AS is_delete
    FROM core_events
    WHERE activity IN ('Delete Purchase Order Item', 'Reactivate Purchase Order Item')
),

payment_status AS (
    SELECT
        payments.case_id,
        COALESCE((
            SELECT delete_marks.is_delete
            FROM delete_marks
            WHERE
                delete_marks.case_id = payments.case_id
                AND delete_marks.ord < payments.ord
            ORDER BY delete_marks.ord DESC
            LIMIT 1
        ), FALSE) AS paid_in_deleted_status
    FROM core_events AS payments
    WHERE payments.is_payment
),

paid_while_deleted AS (
    SELECT case_id
    FROM payment_status
    GROUP BY case_id
    HAVING BOOL_OR(paid_in_deleted_status)
)

SELECT
    cases.case_id,
    paid_while_deleted.case_id IS NOT NULL AS paid_while_deleted,
    CASE
        WHEN NOT cases.in_payment_model THEN NULL
        ELSE
            cases.event_observed = 0
            AND NOT cases.deleted_for_real
            AND cases.log_end_days > 180
    END AS stale_180
FROM cases
LEFT JOIN paid_while_deleted ON cases.case_id = paid_while_deleted.case_id
ORDER BY cases.case_id;
