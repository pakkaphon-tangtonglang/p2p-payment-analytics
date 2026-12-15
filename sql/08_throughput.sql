-- 08_throughput: how long items take and where they wait (PLAN DA 2).
-- Inputs: tables core_events and cases (sql/02_cases.sql).
-- Output: tables throughput_km, throughput_summary, transition_waits, payment_weekdays.
-- Spec: decision log B1, B2, B3, B7, D2 · glossary "จ่ายครั้งแรก", "P75", "หน่วยเวลา"
--   Main number (B7): Create -> first payment (B1) for the payment model; consignment:
--     Create -> first GR net of cancels (B2). Open items are censored at log end. A real delete
--     (B3) is a competing event: the item can never be paid, so median and P90 come from the
--     Aalen-Johansen cumulative incidence (first time CIF(t) >= 0.5 / 0.9; NULL = not reached).
--     1 - KM with deletes censored (as the P75 thresholds of B4 use) overstates the paid share
--     (Austin, Lee & Fine 2016) and is kept as km_* for comparison, as is the median over
--     finished items only, which earlier work mostly reported.
--   transition_waits: time between consecutive events of a case in (timestamp, file order),
--     as recorded (Cancel events included), "Vendor creates" left out as in core_events.
--   payment_weekdays: payment CIs (B11) per month by weekday in Europe/Amsterdam (D2).

SET TimeZone = 'UTC';

CREATE OR REPLACE TABLE throughput_outcomes AS
SELECT
    case_id,
    item_category,
    'Create -> first payment' AS measure,
    duration_days AS t_days,
    event_observed = 1 AS done,
    event_observed = 0 AND deleted_for_real AS deleted
FROM cases
WHERE in_payment_model
UNION ALL
SELECT
    case_id,
    item_category,
    'Create -> first GR' AS measure,
    consignment_duration_days AS t_days,
    consignment_event_observed = 1 AS done,
    consignment_event_observed = 0 AND deleted_for_real AS deleted
FROM cases
WHERE NOT in_payment_model;


-- Kaplan-Meier: S(t) = product over event times u <= t of (1 - d(u) / n(u)), deletes censored.
-- Aalen-Johansen (B3): CIF(t) = sum over u <= t of S_all(u-) * d(u) / n(u), where S_all is the
-- KM of "done or deleted" (either event ends the time at risk).
CREATE OR REPLACE TABLE throughput_km AS
WITH
per_time AS (
    SELECT
        item_category,
        t_days,
        COUNT(*) FILTER (WHERE done) AS n_done,
        COUNT(*) FILTER (WHERE deleted) AS n_deleted,
        COUNT(*) AS n_leaving
    FROM throughput_outcomes
    GROUP BY item_category, t_days
),

at_risk AS (
    SELECT
        item_category,
        t_days,
        n_done,
        n_deleted,
        SUM(n_leaving) OVER (
            PARTITION BY item_category
            ORDER BY t_days DESC
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        )::BIGINT AS n_at_risk
    FROM per_time
),

factors AS (
    SELECT
        item_category,
        t_days,
        n_done,
        n_deleted,
        n_at_risk,
        -- a factor of 0 (everyone left at risk ends) makes S = 0 from then on
        CASE WHEN n_done < n_at_risk THEN LN(1.0 - n_done / n_at_risk) ELSE 0 END AS log_factor,
        n_done = n_at_risk AS reaches_zero,
        CASE
            WHEN n_done + n_deleted < n_at_risk
                THEN LN(1.0 - (n_done + n_deleted) / n_at_risk)
            ELSE 0
        END AS log_factor_all,
        n_done + n_deleted = n_at_risk AS all_reaches_zero
    FROM at_risk
),

curves AS (
    SELECT
        item_category,
        t_days,
        n_done,
        n_deleted,
        n_at_risk,
        CASE
            WHEN BOOL_OR(reaches_zero) OVER cumulative THEN 0.0
            ELSE EXP(SUM(log_factor) OVER cumulative)
        END AS survival,
        -- S_all just before t: the product over earlier times only
        CASE
            WHEN COALESCE(BOOL_OR(all_reaches_zero) OVER earlier, FALSE) THEN 0.0
            ELSE EXP(COALESCE(SUM(log_factor_all) OVER earlier, 0.0))
        END AS survival_all_before
    FROM factors
    WINDOW
        cumulative AS (
            PARTITION BY item_category
            ORDER BY t_days
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ),
        earlier AS (
            PARTITION BY item_category
            ORDER BY t_days
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        )
)

SELECT
    item_category,
    t_days,
    n_done,
    n_deleted,
    n_at_risk,
    survival,
    SUM(survival_all_before * n_done / n_at_risk) OVER (
        PARTITION BY item_category
        ORDER BY t_days
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS cumulative_incidence
FROM curves
ORDER BY item_category, t_days;


CREATE OR REPLACE TABLE throughput_summary AS
WITH
counts AS (
    SELECT
        item_category,
        ANY_VALUE(measure) AS measure,
        COUNT(*) AS n_cases,
        COUNT(*) FILTER (WHERE done) AS n_done,
        MEDIAN(t_days) FILTER (WHERE done) AS done_only_median_days,
        QUANTILE_CONT(t_days, 0.9) FILTER (WHERE done) AS done_only_p90_days
    FROM throughput_outcomes
    GROUP BY item_category
),

km AS (
    -- 1e-9: S(t) and CIF(t) are sums / products of floats, so an exact 0.5 may miss it by a hair
    SELECT
        item_category,
        MIN(t_days) FILTER (WHERE cumulative_incidence >= 0.5 - 1e-9) AS median_days,
        MIN(t_days) FILTER (WHERE cumulative_incidence >= 0.9 - 1e-9) AS p90_days,
        MAX(cumulative_incidence) AS highest_incidence,
        MIN(t_days) FILTER (WHERE survival <= 0.5 + 1e-9) AS km_median_days,
        MIN(t_days) FILTER (WHERE survival <= 0.1 + 1e-9) AS km_p90_days,
        MIN(survival) AS km_lowest_survival
    FROM throughput_km
    GROUP BY item_category
)

SELECT
    counts.item_category,
    counts.measure,
    counts.n_cases,
    counts.n_done,
    km.median_days,
    km.p90_days,
    km.highest_incidence,
    km.km_median_days,
    km.km_p90_days,
    km.km_lowest_survival,
    counts.done_only_median_days,
    counts.done_only_p90_days,
    1.0 - counts.n_done / counts.n_cases AS share_not_done
FROM counts
INNER JOIN km ON counts.item_category = km.item_category
ORDER BY counts.item_category;


CREATE OR REPLACE TABLE transition_waits AS
WITH
steps AS (
    SELECT
        core_events.case_id,
        cases.item_category,
        core_events.activity AS from_activity,
        LEAD(core_events.activity) OVER (
            PARTITION BY core_events.case_id ORDER BY core_events.ord
        ) AS to_activity,
        (
            EPOCH(
                LEAD(core_events.event_ts) OVER (
                    PARTITION BY core_events.case_id ORDER BY core_events.ord
                )
            )
            - EPOCH(core_events.event_ts)
        ) / 86400.0 AS wait_days
    FROM core_events
    INNER JOIN cases ON core_events.case_id = cases.case_id
),

scoped AS (
    SELECT
        'All' AS item_category,
        case_id,
        from_activity,
        to_activity,
        wait_days
    FROM steps
    WHERE to_activity IS NOT NULL
    UNION ALL
    SELECT
        item_category,
        case_id,
        from_activity,
        to_activity,
        wait_days
    FROM steps
    WHERE to_activity IS NOT NULL
)

SELECT
    item_category,
    from_activity,
    to_activity,
    COUNT(*) AS n_transitions,
    COUNT(DISTINCT case_id) AS n_cases,
    MEDIAN(wait_days) AS median_wait_days,
    QUANTILE_CONT(wait_days, 0.9) AS p90_wait_days,
    SUM(wait_days) AS total_wait_days
FROM scoped
GROUP BY item_category, from_activity, to_activity
ORDER BY item_category ASC, total_wait_days DESC;


-- DAYOFWEEK: 0 = Sunday, so 4 = Thursday and 5 = Friday
CREATE OR REPLACE TABLE payment_weekdays AS
WITH
payments AS (
    SELECT TIMEZONE('Europe/Amsterdam', event_ts) AS local_ts
    FROM core_events
    WHERE is_payment
)

SELECT
    DATE_TRUNC('month', local_ts) AS payment_month,
    COUNT(*) AS n_payments,
    AVG(CASE WHEN DAYOFWEEK(local_ts) = 4 THEN 1.0 ELSE 0.0 END) AS thursday_share,
    AVG(CASE WHEN DAYOFWEEK(local_ts) = 5 THEN 1.0 ELSE 0.0 END) AS friday_share
FROM payments
GROUP BY DATE_TRUNC('month', local_ts)
ORDER BY payment_month;
