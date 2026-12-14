-- 09_deviations: case attributes and the deviation table per category (PLAN DA 3).
-- Inputs: raw_events, cases, case_compliance, case_flags, case_slow (sql/02-05).
-- Output: tables case_attributes, deviation_summary.
-- Spec: decision log B4, B5, B10, D3 · glossary "Compliant", "ช้ากว่าปกติ", "ลบแล้วจ่าย", "นิ่ง"
--   case_attributes: vendor, spend area, document type (constant within a case in this log) and
--     the net worth of the first Create (EUR, scaled by the data owner: shares only, not money).
--   Compliance is judged on complete cases only (B5); the share still open is reported next to it.
--   "Slow" uses the locked train P75 (B4); a category without P75 has no label (NULL).

SET TimeZone = 'UTC';

CREATE OR REPLACE TABLE case_attributes AS
SELECT
    case_id,
    ANY_VALUE(vendor) AS vendor,
    COALESCE(NULLIF(ANY_VALUE(spend_area), ''), '(missing)') AS spend_area,
    ANY_VALUE(document_type) AS document_type,
    FIRST(net_worth_eur ORDER BY timestamp, event_seq) FILTER (
        WHERE activity = 'Create Purchase Order Item'
    ) AS net_worth_eur
FROM raw_events
GROUP BY case_id;


CREATE OR REPLACE TABLE deviation_summary AS
WITH
joined AS (
    SELECT
        cases.item_category,
        cases.is_complete,
        case_compliance.compliant,
        case_compliance.compliant_ckm,
        case_compliance.ci_without_ir,
        case_flags.paid_while_deleted,
        case_flags.stale_180,
        case_slow.slow_p75,
        GREATEST(case_attributes.net_worth_eur, 0) AS value_eur
    FROM cases
    INNER JOIN case_compliance ON cases.case_id = case_compliance.case_id
    INNER JOIN case_flags ON cases.case_id = case_flags.case_id
    INNER JOIN case_slow ON cases.case_id = case_slow.case_id
    INNER JOIN case_attributes ON cases.case_id = case_attributes.case_id
),

scoped AS (
    SELECT
        'All' AS item_category,
        is_complete,
        compliant,
        compliant_ckm,
        ci_without_ir,
        paid_while_deleted,
        stale_180,
        slow_p75,
        value_eur
    FROM joined
    UNION ALL
    SELECT
        item_category,
        is_complete,
        compliant,
        compliant_ckm,
        ci_without_ir,
        paid_while_deleted,
        stale_180,
        slow_p75,
        value_eur
    FROM joined
)

SELECT
    item_category,
    COUNT(*) AS n_cases,
    COUNT(*) FILTER (WHERE is_complete) AS n_complete,
    AVG(CASE WHEN is_complete THEN 1.0 ELSE 0.0 END) AS complete_share,
    AVG(CASE WHEN compliant THEN 1.0 ELSE 0.0 END) FILTER (
        WHERE compliant IS NOT NULL
    ) AS compliant_share,
    AVG(CASE WHEN compliant_ckm THEN 1.0 ELSE 0.0 END) FILTER (
        WHERE compliant_ckm IS NOT NULL
    ) AS compliant_ckm_share,
    COUNT(*) FILTER (WHERE NOT compliant) AS n_not_compliant,
    COUNT(*) FILTER (WHERE ci_without_ir) AS n_ci_without_ir,
    COUNT(*) FILTER (WHERE paid_while_deleted) AS n_paid_while_deleted,
    COUNT(*) FILTER (WHERE stale_180) AS n_stale_180,
    COUNT(*) FILTER (WHERE slow_p75 IS NOT NULL) AS n_slow_labelled,
    AVG(slow_p75::DOUBLE) AS slow_share,
    SUM(value_eur) AS value_eur,
    SUM(value_eur) FILTER (WHERE slow_p75 = 1) / SUM(value_eur) FILTER (
        WHERE slow_p75 IS NOT NULL
    ) AS slow_value_share,
    SUM(value_eur) FILTER (WHERE NOT compliant) / SUM(value_eur) FILTER (
        WHERE compliant IS NOT NULL
    ) AS not_compliant_value_share
FROM scoped
GROUP BY item_category
ORDER BY item_category;
