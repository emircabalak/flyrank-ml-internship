# Which pages should an editor refresh first?

My FlyRank ML internship project (summer 2026). The task is to rank already-visible pages by how likely they
are to be losing search traffic, using only signals known before the drop. The data is an anonymized slice
of 30,000 pages from 32 clients.

- **Paper:** [`work/capstone_report.md`](work/capstone_report.md) ([deployed version](https://emircabalak.github.io/flyrank-ml-internship/))
- **Experiment harness:** [`work/experiments/`](work/experiments/). 12 model families, a 44-entry ledger,
  5-fold client-grouped CV over several seeds, a 6-client lockbox that was read once, and a permutation control.

## Results

| | AUC | Precision@50 |
|---|---|---|
| base rate | 0.50 | 0.60 |
| CTR-fix rule (Week 4 baseline) | 0.57 | 0.60 |
| staleness ranker | 0.48 | 0.66 |
| logistic regression, client-grouped CV | 0.64 | 0.81 |

**What I found when I tried to break it** (report §8a). The label compares the last 30 days with the previous
30. A model that only sees the previous month's traffic (3 columns) matches the full model's AUC (0.623 vs
0.627, difference CI −0.009 to +0.018). Content signals on their own are near chance (AUC 0.51). So most of
the skill is regression to the mean, and content features add only a small lift at the top of the list.
Leakage escalates fast too: AUC goes from 0.63 honest to 0.95 with the last-30-day window and 0.997 with the
raw trend column.

## Reproduce

```
pip install -r requirements.txt
python work/experiments/run_experiments.py verify     # lockbox + permutation control
python work/experiments/mean_reversion_check.py       # regression-to-the-mean check
```

The internship starter instructions are in [GUIDE.md](GUIDE.md) and [SETUP.md](SETUP.md).
