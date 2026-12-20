# Building a Credit Scorecard from Scratch

Lenders use points-based scorecards to approve or decline credit. I wanted to understand every step, so I built one from scratch in Python and SQL on 1,000 real loans: binning, weight of evidence, information value, a logistic regression, scaling to points, validation, cutoff strategy, and the reason codes a declined applicant would see.

**Data:** the German Credit data (Statlog, UCI Machine Learning Repository, CC BY 4.0), `german_credit.csv` is the copy bundled with the `scorecardpy` package (MIT). 1,000 loans from a German bank, 30% labeled bad.
**Tools:** Python (pandas, statsmodels, scikit-learn, matplotlib), SQL in DuckDB.

## Key findings

**1. Ten characteristics are enough.** I binned 17 candidate characteristics on the training set (700 loans) and measured how well each separates good and bad loans with information value (IV). Checking account balance is the strongest by far (IV 0.63), followed by loan length, credit history, and savings. Five characteristics have almost no signal. "Most valuable property" passed the IV screen but added nothing once housing and the rest were in the model (p = 0.72), so I dropped it.

![Information value](fig1_information_value.png)

**2. The points table.** The model is scaled so that 600 points means 50-to-1 odds of a good loan, and every 20 points doubles the odds. Scores run from 400 to 646. A few rows from `output/points_table.csv`:

| Characteristic | Bin | Points |
|---|---|---|
| Checking account | No checking account | 78 |
| | 200 DM or more | 54 |
| | 0 to 200 DM | 42 |
| | Overdrawn (below 0 DM) | 34 |
| Loan length | Under 9 months | 84 |
| | 9 to 16 months | 59 |
| | 17 to 34 months | 47 |
| | 35 to 47 months | 40 |
| | 48 months or more | 28 |

Loan length has the widest spread of points (56) even though checking balance has the higher IV. Points depend on the coefficient as well as the WoE.

**3. It holds up on held-out loans.** On the 300 loans the model never saw:

| Check | Result |
|---|---|
| AUC | 0.79 (bootstrap 95% CI 0.73 to 0.85); 0.82 on training |
| Gini | 0.58 |
| KS | 0.51, widest at 511 points |
| PSI, training vs. test scores | 0.03 (stable) |
| One-hot logistic regression, same inputs | AUC 0.79 |
| Gradient boosting, same inputs | AUC 0.79 |

The scorecard does as well as the two benchmarks while staying something a credit officer can read line by line.

![Score distribution](fig2_score_distribution.png)

**4. Bad rate falls as the score rises.** The lowest-scoring tenth of test applicants went bad 73% of the time and the highest-scoring tenth 3%. The bottom three deciles hold 60% of all bad loans. The red line is the bad rate the score itself implies; it tracks the observed rates, with some noise from 30 loans per decile.

![Bad rate by score decile](fig3_bad_rate_by_score.png)

**5. Picking a cutoff.** `bands.sql` builds the cutoff table in DuckDB (all 1,000 applicants):

| Approve at or above | Approval rate | Bad rate among approved | Bads declined | Goods declined |
|---|---|---|---|---|
| 480 | 82% | 22% | 41% | 9% |
| 500 | 68% | 17% | 62% | 19% |
| 510 | 60% | 13% | 74% | 26% |
| 520 | 50% | 10% | 83% | 35% |
| 540 | 34% | 6% | 94% | 55% |

Where to set the line depends on what a bad loan costs compared with the profit on a good one. I built a separate [cutoff simulator](https://github.com/jamieli1201/loan-cutoff-simulator) that uses this score distribution to work that out.

**6. Reason codes.** For each declined applicant, the characteristics where they lost the most points compared with the best bin are the reasons given. The lowest-scoring test applicant (424 points) gets: loan length of 48 months or more, an overdrawn checking account, and savings under 100 DM.

## Choices worth explaining

- **Characteristics left out on purpose.** The data includes sex and marital status, age, and foreign-worker status. U.S. fair lending rules (ECOA and Regulation B) bar or tightly restrict using these in credit decisions, so I excluded them before modeling instead of letting the model pick them up.
- **Bins are learned on training data only.** Numeric bins come from a shallow decision tree and are then merged until the bad rate moves in one direction, so the points never zig-zag. Categories with under 5% of loans are merged with the neighbor that has the closest bad rate.
- **Monotonic and readable over squeezing out AUC.** With 1,000 loans, a more flexible model mostly fits noise, and the benchmarks above show it would not have helped.

## Limitations

- **Small and old.** 1,000 loans from a German bank in the 1970s, with amounts in Deutsche Marks. The confidence interval on test AUC is wide.
- **Only approved loans are observed.** Some patterns look backwards because of this. Applicants with a "critical account" history have the lowest bad rate in the data, probably because the bank only lent to the strongest of them. A real build would need reject inference to deal with this.
- **Bads are oversampled.** 30% bad is far above a real portfolio, so the probabilities the score implies describe this sample, not a live book. The ranking is what carries over.

## How to run

```bash
pip install -r requirements.txt
python build.py          # tables in output/, figures in the repo root
python -m pytest -q      # unit tests for WoE, IV, binning, scaling, KS, PSI, reason codes
```

| File | What it does |
|---|---|
| `scorecard.py` | Binning, WoE and IV, points scaling, KS, PSI, reason codes |
| `build.py` | Runs the full build and writes every table and figure |
| `bands.sql` | Gains table and cutoff strategy in DuckDB |
| `test_scorecard.py` | Unit tests |
| `output/` | Points table, IV, gains table, cutoff table, scored applicants, metrics |

---
*Jamie Li · Economics, University of Michigan · [LinkedIn](https://www.linkedin.com/in/jamieli1201)*
