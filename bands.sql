-- Score band analysis in DuckDB. build.py registers the scored applicants
-- as a table called `scored` with columns:
--   id, sample ('train' or 'test'), score, pd_model, bad (1 = bad, 0 = good)

-- name: gains_table
-- Test applicants split into score deciles, riskiest first, with the share of
-- all bads captured as you move up the table.
WITH banded AS (
    SELECT *, NTILE(10) OVER (ORDER BY score) AS decile
    FROM scored
    WHERE sample = 'test'
),
by_decile AS (
    SELECT decile,
           MIN(score)              AS min_score,
           MAX(score)              AS max_score,
           COUNT(*)                AS applicants,
           SUM(bad)                AS bads,
           AVG(bad)                AS observed_bad_rate,
           AVG(pd_model)           AS predicted_bad_rate
    FROM banded
    GROUP BY decile
)
SELECT *,
       SUM(bads) OVER (ORDER BY decile) * 1.0 / SUM(bads) OVER () AS cum_share_of_bads
FROM by_decile
ORDER BY decile;

-- name: cutoff_strategy
-- What happens at each possible cutoff if everyone at or above it is approved
-- (all 1,000 applicants, scores in steps of 10).
WITH cutoffs AS (
    SELECT UNNEST(RANGE(420, 621, 10)) AS cutoff
)
SELECT c.cutoff,
       AVG(CASE WHEN s.score >= c.cutoff THEN 1.0 ELSE 0 END)           AS approval_rate,
       SUM(CASE WHEN s.score >= c.cutoff THEN s.bad END) * 1.0
         / NULLIF(SUM(CASE WHEN s.score >= c.cutoff THEN 1 END), 0)     AS bad_rate_approved,
       SUM(CASE WHEN s.score <  c.cutoff THEN s.bad ELSE 0 END) * 1.0
         / SUM(s.bad)                                                   AS share_of_bads_declined,
       SUM(CASE WHEN s.score <  c.cutoff THEN 1 - s.bad ELSE 0 END) * 1.0
         / SUM(1 - s.bad)                                               AS share_of_goods_declined
FROM cutoffs c CROSS JOIN scored s
GROUP BY c.cutoff
ORDER BY c.cutoff;
