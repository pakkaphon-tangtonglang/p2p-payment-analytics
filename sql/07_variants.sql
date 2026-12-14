-- 07_variants: the activity path of each case and how often each path occurs (PLAN DA 1).
-- Inputs: tables core_events and cases (sql/02_cases.sql).
-- Output: tables case_variants, variant_counts, variant_coverage.
-- Spec: decision log B12, glossary "Variant"
--   exact (main) = every activity of the case in (timestamp, file order) (D-B9 2.6), repeats
--     kept, "Vendor creates ..." left out as in core_events (D-B6).
--   collapsed (secondary) = exact with runs of the same activity counted once; a repeat that is
--     not adjacent (GR > IR > GR) stays.
--   Open cases have unfinished paths, so variant_counts also counts complete cases only
--     (glossary "Case ที่จบ").
--   item_category = 'All' is the whole log; ties in frequency are ranked by the path text.

SET TimeZone = 'UTC';

CREATE OR REPLACE TABLE case_variants AS
WITH
marked AS (
    SELECT
        case_id,
        ord,
        activity,
        -- the first event of a case has no previous activity: it starts a run
        COALESCE(
            activity != LAG(activity) OVER (PARTITION BY case_id ORDER BY ord), TRUE
        ) AS starts_run
    FROM core_events
),

paths AS (
    SELECT
        case_id,
        STRING_AGG(activity, ' > ' ORDER BY ord) AS variant,
        COUNT(*) AS n_events
    FROM marked
    GROUP BY case_id
),

collapsed AS (
    SELECT
        case_id,
        STRING_AGG(activity, ' > ' ORDER BY ord) AS variant_collapsed
    FROM marked
    WHERE starts_run
    GROUP BY case_id
)

SELECT
    paths.case_id,
    cases.item_category,
    cases.is_complete,
    paths.variant,
    collapsed.variant_collapsed,
    paths.n_events
FROM paths
INNER JOIN collapsed ON paths.case_id = collapsed.case_id
INNER JOIN cases ON paths.case_id = cases.case_id
ORDER BY paths.case_id;


CREATE OR REPLACE TABLE variant_counts AS
WITH
by_definition AS (
    SELECT
        'exact' AS definition,
        item_category,
        variant,
        is_complete
    FROM case_variants
    UNION ALL
    SELECT
        'collapsed' AS definition,
        item_category,
        variant_collapsed AS variant,
        is_complete
    FROM case_variants
),

scoped AS (
    SELECT
        definition,
        'All' AS item_category,
        variant,
        is_complete
    FROM by_definition
    UNION ALL
    SELECT
        definition,
        item_category,
        variant,
        is_complete
    FROM by_definition
),

counted AS (
    SELECT
        definition,
        item_category,
        variant,
        COUNT(*) AS n_cases,
        COUNT(*) FILTER (WHERE is_complete) AS n_complete
    FROM scoped
    GROUP BY definition, item_category, variant
),

ranked AS (
    SELECT
        definition,
        item_category,
        variant,
        n_cases,
        n_complete,
        ROW_NUMBER() OVER (
            PARTITION BY definition, item_category ORDER BY n_cases DESC, variant ASC
        ) AS variant_rank,
        SUM(n_cases) OVER (
            PARTITION BY definition, item_category
            ORDER BY n_cases DESC, variant ASC
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        )::BIGINT AS cum_cases,
        SUM(n_cases) OVER (PARTITION BY definition, item_category)::BIGINT AS category_cases
    FROM counted
)

SELECT
    definition,
    item_category,
    variant_rank,
    variant,
    n_cases,
    n_complete,
    cum_cases,
    n_cases::DOUBLE / category_cases AS case_share,
    cum_cases::DOUBLE / category_cases AS cum_share
FROM ranked
ORDER BY definition, item_category, variant_rank;


-- variants_for_80pct: fewest most-frequent variants that cover >= 80% of the cases
-- (compared in whole numbers, so exactly 80% counts)
CREATE OR REPLACE TABLE variant_coverage AS
WITH
totals AS (
    SELECT
        definition,
        item_category,
        SUM(n_cases)::BIGINT AS n_cases
    FROM variant_counts
    GROUP BY definition, item_category
)

SELECT
    totals.definition,
    totals.item_category,
    COUNT(*) AS n_variants,
    ANY_VALUE(totals.n_cases) AS n_cases,
    MIN(variant_counts.variant_rank) FILTER (
        WHERE variant_counts.cum_cases * 10 >= totals.n_cases * 8
    ) AS variants_for_80pct,
    COUNT(*) FILTER (WHERE variant_counts.n_cases = 1) AS singleton_variants
FROM variant_counts
INNER JOIN totals
    ON
        variant_counts.definition = totals.definition
        AND variant_counts.item_category = totals.item_category
GROUP BY totals.definition, totals.item_category
ORDER BY totals.definition, totals.item_category;
