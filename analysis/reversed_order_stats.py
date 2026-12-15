"""Statistics for the reversed task order (Qwen2.5-0.5B, seeds 42-44) without scipy.

Usage: python3 reversed_order_stats.py <dir_with_s42_runs> <dir_with_s43_s44_runs>
Exact McNemar (binomial), Holm correction, seed-level paired t-test (df = 2, closed form),
sign test over seed-step pairs, and Spearman correlations with permutation p-values.
"""
import glob
import json
import math
import sys

import numpy as np


def binom_p(k, n):
    """Two-sided exact binomial test with p = 0.5."""
    if n == 0:
        return 1.0
    probs = [math.comb(n, i) / 2 ** n for i in range(n + 1)]
    return min(1.0, sum(q for q in probs if q <= probs[k] * (1 + 1e-7)))


def holm(pvals):
    p = np.asarray(pvals, float)
    adj, running = np.empty_like(p), 0.0
    for rank, i in enumerate(np.argsort(p)):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def ranks(a):
    a = np.asarray(a, float)
    r = np.empty(len(a))
    r[a.argsort()] = np.arange(len(a))
    for v in np.unique(a):
        r[a == v] = r[a == v].mean()
    return r


def spearman_perm(x, y, n=200_000, seed=0):
    rx, ry = ranks(x), ranks(y)
    rho = np.corrcoef(rx, ry)[0, 1]
    rng = np.random.default_rng(seed)
    perm = np.array([np.corrcoef(rx, rng.permutation(ry))[0, 1] for _ in range(n)])
    return rho, float((np.abs(perm) >= abs(rho) - 1e-12).mean())


def main(dirs):
    runs = {}
    for d in dirs:
        for f in glob.glob(f"{d}/qwen0.5b_reversed_*.json"):
            r = json.load(open(f))
            runs[(r["method"], r["seed"])] = r
    seeds = sorted({s for _, s in runs})
    print("eval hashes:", {r["eval_items_sha256"][:8] for r in runs.values()})

    for t in (1, 2, 3):
        for m in ("FFT", "LoRA"):
            st = [runs[(m, s)]["steps"][t] for s in seeds]
            f = [x["forgetting_pp"] for x in st]
            print(f"step {t} {st[0]['task']:<10} {m:<4} dF {np.mean(f):5.2f} ± {np.std(f, ddof=1):.2f} "
                  f"acc {np.mean([x['old_acc'] for x in st]):.1f} "
                  f"letter mass {np.mean([x['mean_letter_mass'] for x in st]):.2f} "
                  f"gain {np.mean([x['learning_gain'] for x in st]):.2f}")
        d = np.array([runs[("FFT", s)]["steps"][t]["forgetting_pp"] - runs[("LoRA", s)]["steps"][t]["forgetting_pp"]
                      for s in seeds])
        tt = d.mean() / (d.std(ddof=1) / math.sqrt(len(d)))
        p = 1 - abs(tt) / math.sqrt(2 + tt * tt) if len(d) == 3 else float("nan")
        print(f"  gap {d.mean():.2f} ± {d.std(ddof=1):.2f}, paired t = {tt:.2f}, p (df=2) = {p:.3f}")

    print("per-seed McNemar LoRA vs FFT, Holm over the three steps:")
    for s in seeds:
        ps = []
        for t in (1, 2, 3):
            cl = np.array(runs[("LoRA", s)]["eval"][str(t)]["correct"])
            cf = np.array(runs[("FFT", s)]["eval"][str(t)]["correct"])
            n10, n01 = int(((cl == 1) & (cf == 0)).sum()), int(((cl == 0) & (cf == 1)).sum())
            ps.append(binom_p(n10, n10 + n01))
        print(f"  seed {s}: " + ", ".join(f"{q:.2g}" for q in holm(ps)))

    diffs = [runs[("FFT", s)]["steps"][t]["forgetting_pp"] - runs[("LoRA", s)]["steps"][t]["forgetting_pp"]
             for s in seeds for t in (1, 2, 3)]
    k = sum(x > 0 for x in diffs)
    print(f"sign test: {k}/{len(diffs)} favour LoRA, p = {binom_p(k, len(diffs)):.4f}")

    steps = [x for r in runs.values() for x in r["steps"][1:]]
    rho, p = spearman_perm([x["mean_letter_mass"] for x in steps], [x["forgetting_pp"] for x in steps])
    print(f"letter mass vs forgetting: rho = {rho:.2f}, p = {p:.4f}, n = {len(steps)}")
    rho, p = spearman_perm([x["learning_gain"] for x in steps], [x["forgetting_pp"] for x in steps])
    print(f"learning gain vs forgetting: rho = {rho:.2f}, p = {p:.4f}, n = {len(steps)}")


if __name__ == "__main__":
    main(sys.argv[1:])
