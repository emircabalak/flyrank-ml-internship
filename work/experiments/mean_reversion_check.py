"""Is the model's skill just regression to the mean?

The label ("slipping") compares the last 30 days with the previous 30 days, and the previous-30-day
traffic columns are model features. A page that had an unusually good previous month will tend to
fall back regardless of anything about its content. This script reuses the experiment harness
(same dev clients, seeded client folds and lockbox) and compares:

  full          the shipped final config
  traffic_only  only log prev-30d impressions/clicks/sessions (a pure mean-reversion model)
  no_traffic    the final config with the prev-30d columns removed (content signals only)

Run:  python work/experiments/mean_reversion_check.py
"""
import json
import numpy as np
from run_experiments import (load, pick_lockbox, evaluate, lockbox_eval, build_maps, build_matrix,
                             DEV_SEEDS, FRESH_SEEDS, PREV, HERE)

FINAL = json.load(open(HERE / "results_summary.json"))["final_config"]
VARIANTS = {
    "full": FINAL,
    "traffic_only": {**FINAL, "num": [], "cats": [], "missing_flags": [], "log1p_prev": True},
    "no_traffic": {**FINAL, "num": [c for c in FINAL["num"] if c not in PREV], "log1p_prev": False},
}


def paired_ci(a, b, n=10000, seed=0):
    """95% bootstrap CI of mean(a - b) over paired folds."""
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    df = load()
    lockbox = pick_lockbox(df)
    dev = set(df["client_id"].unique()) - lockbox
    groups = build_matrix(FINAL, df, dev)[2]
    maps = build_maps(groups, DEV_SEEDS + FRESH_SEEDS)  # same client folds for every variant
    res, out = {}, {}
    for name, cfg in VARIANTS.items():
        r = evaluate(cfg, df, dev, maps=maps)
        la, lp = lockbox_eval(cfg, df, dev, lockbox)
        res[name] = r
        out[name] = {"cv_auc": round(r["auc_mean"], 4), "cv_auc_std": round(r["auc_std"], 4),
                     "cv_p50": round(r["p50_mean"], 3), "lockbox_auc": round(la, 4),
                     "lockbox_p50": round(lp, 3)}
        print(f"{name:13s} CV AUC {r['auc_mean']:.4f}±{r['auc_std']:.4f}  P@50 {r['p50_mean']:.3f}"
              f"  | lockbox AUC {la:.4f}  P@50 {lp:.3f}")
    for other in ("traffic_only", "no_traffic"):
        for m in ("auc", "p50"):
            d, lo, hi = paired_ci(res["full"][m + "_folds"], res[other][m + "_folds"])
            out[f"full_minus_{other}_{m}"] = [round(d, 4), round(lo, 4), round(hi, 4)]
            print(f"full - {other:12s} {m}: {d:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  (30 paired folds)")
    json.dump(out, open(HERE / "mean_reversion_results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
