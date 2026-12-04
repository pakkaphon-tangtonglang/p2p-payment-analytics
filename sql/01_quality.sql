-- 01_quality: facts about raw_events, one row per fact. Nothing is filtered (D-B6: keep every PO).
-- Input: view raw_events (case_id, activity, event_seq, timestamp, item_category).
-- Output: table quality_checks (check_name, fact_value). Values are text so one column fits all.
-- Python (p2p.transform.quality) compares them with the expected values and stops on a mismatch.

SET TimeZone = 'UTC';  -- strftime on TIMESTAMPTZ uses the session time zone (D-B9 2.1: UTC)

CREATE OR REPLACE TABLE quality_checks AS
WITH
events AS (
    SELECT
        raw_events.case_id,
        raw_events.activity,
        raw_events.item_category,
        raw_events.timestamp AS event_ts
    FROM raw_events
),

case_ids AS (
    SELECT DISTINCT case_id
    FROM events
),

creates AS (
    SELECT
        case_id,
        MIN(event_ts) AS create_ts,
        COUNT(*) AS n_create
    FROM events
    WHERE activity = 'Create Purchase Order Item'
    GROUP BY case_id
),

-- "Vendor creates ..." carries the supplier's document date, not a system time (D-B6)
system_events AS (
    SELECT
        case_id,
        activity,
        event_ts
    FROM events
    WHERE activity NOT LIKE 'Vendor creates%'
),

bounds AS (
    SELECT
        (SELECT MIN(create_ts) FROM creates) AS create_ts_min,
        (SELECT MAX(create_ts) FROM creates) AS create_ts_max,
        (SELECT MAX(event_ts) FROM system_events) AS log_end
),

before_create AS (
    SELECT system_events.activity
    FROM system_events
    INNER JOIN creates ON system_events.case_id = creates.case_id
    WHERE system_events.event_ts < creates.create_ts
),

same_time_groups AS (
    SELECT COUNT(*) AS n_rows
    FROM events
    GROUP BY case_id, activity, event_ts
),

case_category AS (
    SELECT DISTINCT
        case_id,
        item_category
    FROM events
),

facts AS (
    SELECT
        'n_cases' AS check_name,
        COUNT(*)::VARCHAR AS fact_value
    FROM case_ids

    UNION ALL
    SELECT
        'n_events' AS check_name,
        COUNT(*)::VARCHAR AS fact_value
    FROM events

    -- D-B1 and every duration start at the single Create of a case
    UNION ALL
    SELECT
        'cases_without_exactly_one_create' AS check_name,
        COUNT(*)::VARCHAR AS fact_value
    FROM case_ids
    LEFT JOIN creates ON case_ids.case_id = creates.case_id
    WHERE creates.n_create IS DISTINCT FROM 1

    UNION ALL
    SELECT
        'create_ts_min' AS check_name,
        STRFTIME(create_ts_min, '%Y-%m-%dT%H:%M:%SZ') AS fact_value
    FROM bounds

    UNION ALL
    SELECT
        'create_ts_max' AS check_name,
        STRFTIME(create_ts_max, '%Y-%m-%dT%H:%M:%SZ') AS fact_value
    FROM bounds

    -- D-B6: censor date = last system event
    UNION ALL
    SELECT
        'log_end' AS check_name,
        STRFTIME(log_end, '%Y-%m-%dT%H:%M:%SZ') AS fact_value
    FROM bounds

    UNION ALL
    SELECT
        'vendor_creates_outside_window' AS check_name,
        COUNT(*)::VARCHAR AS fact_value
    FROM events
    CROSS JOIN bounds
    WHERE
        events.activity LIKE 'Vendor creates%'
        AND (events.event_ts < bounds.create_ts_min OR events.event_ts > bounds.log_end)

    -- normal: requisitions, SRM, approvals happen before the item exists (clock starts at Create)
    UNION ALL
    SELECT
        'events_before_create' AS check_name,
        COUNT(*)::VARCHAR AS fact_value
    FROM before_create

    -- impossible: a core activity before Create would give a negative duration
    UNION ALL
    SELECT
        'core_events_before_create' AS check_name,
        COUNT(*)::VARCHAR AS fact_value
    FROM before_create
    WHERE
        activity IN (
            'Record Goods Receipt', 'Cancel Goods Receipt',
            'Record Invoice Receipt', 'Cancel Invoice Receipt',
            'Clear Invoice', 'Remove Payment Block',
            'Delete Purchase Order Item', 'Reactivate Purchase Order Item'
        )

    -- not errors: several goods receipts / service entry sheets in the same minute are normal
    UNION ALL
    SELECT
        'same_time_repeats' AS check_name,
        COALESCE(SUM(n_rows - 1), 0)::VARCHAR AS fact_value
    FROM same_time_groups

    -- D-B2: consignment has no invoice or payment at item level
    UNION ALL
    SELECT
        'consignment_cases_with_ir_or_ci' AS check_name,
        COUNT(DISTINCT case_id)::VARCHAR AS fact_value
    FROM events
    WHERE
        item_category = 'Consignment'
        AND activity IN ('Record Invoice Receipt', 'Clear Invoice')

    -- D-B5: 2-way has no goods receipt
    UNION ALL
    SELECT
        'two_way_cases_with_gr' AS check_name,
        COUNT(DISTINCT case_id)::VARCHAR AS fact_value
    FROM events
    WHERE
        item_category = '2-way match'
        AND activity = 'Record Goods Receipt'

    UNION ALL
    SELECT
        'cases: ' || item_category AS check_name,
        COUNT(*)::VARCHAR AS fact_value
    FROM case_category
    GROUP BY item_category
)

SELECT
    check_name,
    fact_value
FROM facts
ORDER BY check_name;
