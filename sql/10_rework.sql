-- 10_rework: how often items are reworked and who concentrates it (PLAN DA 4).
-- Inputs: core_events, cases, case_attributes (sql/09_deviations.sql).
-- Output: tables case_rework, rework_by_dimension, rework_pareto.
-- Spec: decision log B13 · glossary "Rework"
--   rework event = Change Price, Change Quantity, Cancel Goods Receipt, Cancel Invoice Receipt,
--     Cancel Subsequent Invoice: a record is entered again or corrected. Other changes
--     (approval, delivery indicator, storage location, currency, ...) are not counted.
--   rework_by_dimension: per value of vendor / spend area / document type / item category.
--   rework_pareto: fewest values (largest first) that hold >= 80% of the rework events.

SET TimeZone = 'UTC';

CREATE OR REPLACE TABLE case_rework AS
SELECT
    cases.case_id,
    COUNT(core_events.case_id) FILTER (
        WHERE core_events.activity = 'Change Price'
    ) AS n_change_price,
    COUNT(core_events.case_id) FILTER (
        WHERE core_events.activity = 'Change Quantity'
    ) AS n_change_quantity,
    COUNT(core_events.case_id) FILTER (
        WHERE core_events.activity IN (
            'Cancel Goods Receipt', 'Cancel Invoice Receipt', 'Cancel Subsequent Invoice'
        )
    ) AS n_cancel,
    COUNT(core_events.case_id) FILTER (
        WHERE core_events.activity IN (
            'Change Price',
            'Change Quantity',
            'Cancel Goods Receipt',
            'Cancel Invoice Receipt',
            'Cancel Subsequent Invoice'
        )
    ) AS n_rework
FROM cases
LEFT JOIN core_events ON cases.case_id = core_events.case_id
GROUP BY cases.case_id
ORDER BY cases.case_id;


CREATE OR REPLACE TABLE rework_by_dimension AS
WITH
long AS (
    SELECT
        'vendor' AS dimension,
        case_attributes.vendor AS dim_value,
        case_rework.*
    FROM case_rework
    INNER JOIN case_attributes ON case_rework.case_id = case_attributes.case_id
    UNION ALL
    SELECT
        'spend_area' AS dimension,
        case_attributes.spend_area AS dim_value,
        case_rework.*
    FROM case_rework
    INNER JOIN case_attributes ON case_rework.case_id = case_attributes.case_id
    UNION ALL
    SELECT
        'document_type' AS dimension,
        case_attributes.document_type AS dim_value,
        case_rework.*
    FROM case_rework
    INNER JOIN case_attributes ON case_rework.case_id = case_attributes.case_id
    UNION ALL
    SELECT
        'item_category' AS dimension,
        cases.item_category AS dim_value,
        case_rework.*
    FROM case_rework
    INNER JOIN cases ON case_rework.case_id = cases.case_id
),

grouped AS (
    SELECT
        dimension,
        dim_value,
        COUNT(*) AS n_cases,
        COUNT(*) FILTER (WHERE n_rework > 0) AS n_cases_reworked,
        SUM(n_rework)::BIGINT AS n_rework,
        SUM(n_change_price)::BIGINT AS n_change_price,
        SUM(n_change_quantity)::BIGINT AS n_change_quantity,
        SUM(n_cancel)::BIGINT AS n_cancel
    FROM long
    GROUP BY dimension, dim_value
)

SELECT
    dimension,
    dim_value,
    n_cases,
    n_cases_reworked,
    n_rework,
    n_change_price,
    n_change_quantity,
    n_cancel,
    n_cases_reworked::DOUBLE / n_cases AS reworked_share,
    100.0 * n_rework / n_cases AS rework_per_100_cases,
    ROW_NUMBER() OVER (
        PARTITION BY dimension ORDER BY n_rework DESC, dim_value ASC
    ) AS rework_rank,
    SUM(n_rework) OVER (
        PARTITION BY dimension
        ORDER BY n_rework DESC, dim_value ASC
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    )::BIGINT AS cum_rework,
    n_rework::DOUBLE / SUM(n_rework) OVER (PARTITION BY dimension) AS rework_share
FROM grouped
ORDER BY dimension, rework_rank;


-- whole numbers again, so exactly 80% counts (as in variant_coverage)
CREATE OR REPLACE TABLE rework_pareto AS
WITH
totals AS (
    SELECT
        dimension,
        COUNT(*) AS n_values,
        SUM(n_rework)::BIGINT AS n_rework,
        COUNT(*) FILTER (WHERE n_rework > 0) AS n_values_with_rework
    FROM rework_by_dimension
    GROUP BY dimension
)

SELECT
    totals.dimension,
    ANY_VALUE(totals.n_values) AS n_values,
    ANY_VALUE(totals.n_values_with_rework) AS n_values_with_rework,
    ANY_VALUE(totals.n_rework) AS n_rework,
    MIN(rework_by_dimension.rework_rank) FILTER (
        WHERE rework_by_dimension.cum_rework * 10 >= totals.n_rework * 8
    ) AS values_for_80pct
FROM rework_by_dimension
INNER JOIN totals ON rework_by_dimension.dimension = totals.dimension
GROUP BY totals.dimension
ORDER BY totals.dimension;
