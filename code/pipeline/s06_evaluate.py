"""Step 6 - metrics, multi-seed statistics and paired tests -> results/report_<circuit>.md

For every (circuit, split, seed, model) with SPICE results it computes, on the common eval set:
  coverage per spec (1 - mean relative error, power one-sided - the paper's metric),
  within-5/10/20 % accuracy, the joint pass rate (all six specs at once) two-sided and
  one-sided ("meets spec": merit specs >= (1-tol) target, power <= (1+tol) target).
Then mean +- std over seeds, and paired model comparisons:
  per-seed difference of mean coverage (how many seeds A > B) and a pooled test over all
  (seed, target) pairs: stratified bootstrap 95 % CI + Wilcoxon signed-rank.
Special rows: gan_best<k> (best of k WGAN samples by one-sided violation), random (averaged
over draws), nn1.

Usage:
    python s06_evaluate.py
"""
import argparse
import glob
import json
import os
import re

import numpy as np
from scipy.stats import wilcoxon

from common import (RESULTS_DIR, RUNS_DIR, SPEC_NAMES, load_csv, load_dataset, load_splits,
                    one_sided_violation, rel_err_paper, summarize)

ORDER = ["gan", "gan_best", "lstm", "lstm_T1", "dense_eq", "lstm_ordered", "mlp", "kan_add", "kan",
         "nn1", "random"]
LABEL = {"gan": "WGAN-GP", "gan_best": "WGAN-GP best-of-k", "lstm": "LSTM", "lstm_T1": "LSTM (T=1)",
         "dense_eq": "Dense (same width as LSTM)", "lstm_ordered": "LSTM, ordered/unshuffled data",
         "mlp": "MLP", "kan_add": "Additive-branch MLP ens. (paper 'KAN')", "kan": "KAN (B-spline)",
         "nn1": "1-NN lookup (no learning)", "random": "Random design (null)"}
MAIN = ["gan", "lstm", "mlp", "kan_add", "kan"]


def sort_key(m):
    base = m if m in ORDER else re.sub(r"\d+$", "", m)   # gan_best10 -> gan_best
    return (ORDER.index(base) if base in ORDER else 99, m)


def collect(circuit, split, ds, splits):
    """returns {model: {seed: (sim_specs_list, targets)}}"""
    res = {}
    for seed, sp in splits[split].items():
        tgt = ds["specs"][np.array(sp["eval"])]
        for d in sorted(glob.glob(os.path.join(RUNS_DIR, circuit, split, f"s{seed}", "*"))):
            sims = [load_csv(f) for f in sorted(glob.glob(os.path.join(d, "sim_specs*.csv")),
                                                key=lambda f: (len(f), f))]
            if not sims or any(s.shape != tgt.shape for s in sims):
                continue
            res.setdefault(os.path.basename(d), {})[seed] = (sims, tgt)
    return res


def per_seed_metrics(model, sims, tgt):
    """returns (summary dict, per-target mean relative error) for one seed."""
    if model == "random":  # average metrics over the random draws
        ss = [summarize(s, tgt) for s in sims]
        summ = {k: (np.mean([x[k] for x in ss], axis=0).tolist() if isinstance(ss[0][k], list)
                    else float(np.mean([x[k] for x in ss]))) for k in ss[0]}
        return summ, np.mean([rel_err_paper(s, tgt).mean(1) for s in sims], axis=0)
    s = sims[0]
    return summarize(s, tgt), rel_err_paper(s, tgt).mean(1)


def best_of_k(sims, tgt):
    v = np.stack([one_sided_violation(s, tgt) for s in sims])           # (k, N)
    e = np.stack([rel_err_paper(s, tgt).mean(1) for s in sims])
    pick = np.argmin(v + 1e-6 * e, axis=0)   # fewest violations; ties broken by smallest error
    return np.stack([sims[pick[i]][i] for i in range(len(tgt))])


def fmt(vals, pct=True, digits=1):
    """mean ± std over seeds; pct=False means the values are fractions and are shown in %."""
    scale = 1 if pct else 100
    vals = np.asarray(vals, dtype=float) * scale
    if len(vals) == 1:
        return f"{vals.mean():.{digits}f}"
    return f"{vals.mean():.{digits}f} ± {vals.std(ddof=1):.{digits}f}"


def paired(err_a, err_b, rng, n_boot=5000):
    """err_*: {seed: per-target mean error}; returns stats on coverage difference (A - B) in points."""
    seeds = sorted(set(err_a) & set(err_b))
    per_seed = [100 * (err_b[s].mean() - err_a[s].mean()) for s in seeds]
    diffs = [err_b[s] - err_a[s] for s in seeds]
    pooled = np.concatenate(diffs) * 100
    boots = []
    for _ in range(n_boot):
        boots.append(np.mean(np.concatenate([d[rng.integers(0, len(d), len(d))] for d in diffs])) * 100)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = wilcoxon(np.concatenate([err_a[s] for s in seeds]), np.concatenate([err_b[s] for s in seeds])).pvalue
    return dict(n_seeds=len(seeds), mean=float(pooled.mean()), lo=float(lo), hi=float(hi), p=float(p),
                wins=int(sum(d > 0 for d in per_seed)), per_seed=per_seed)


def report(circuit):
    ds, splits = load_dataset(circuit), load_splits(circuit)
    rng = np.random.default_rng(0)
    lines = [f"# Results - {circuit}", ""]
    counts_file = os.path.join(os.path.dirname(RUNS_DIR), "data", f"{circuit}_counts.json")
    if os.path.exists(counts_file):
        lines += ["Dataset construction counts: `" + open(counts_file).read().replace("\n", " ") + "`", ""]
    allout = {}
    for split in ("random", "grouped"):
        runs = collect(circuit, split, ds, splits)
        if not runs:
            continue
        table, errs = {}, {}
        for model, by_seed in runs.items():
            ms, es = {}, {}
            for seed, (sims, tgt) in by_seed.items():
                ms[seed], es[seed] = per_seed_metrics(model, sims, tgt)
            table[model], errs[model] = ms, es
            if model == "gan" and len(next(iter(by_seed.values()))[0]) > 1:
                k = len(next(iter(by_seed.values()))[0])
                name = f"gan_best{k}"
                table[name], errs[name] = {}, {}
                for seed, (sims, tgt) in by_seed.items():
                    b = best_of_k(sims, tgt)
                    table[name][seed], errs[name][seed] = summarize(b, tgt), rel_err_paper(b, tgt).mean(1)
        models = sorted(table, key=sort_key)
        n_eval = len(next(iter(next(iter(runs.values())).values()))[1])
        lines += [f"## Split: {split}", "",
                  f"Mean ± std over seeds (n = number of seeds); {n_eval} SPICE-verified targets per seed.", "",
                  "| Model | n | Mean coverage | Within-10 % (mean) | Joint 2-sided 10 % | "
                  "Joint 1-sided 5 % | Joint 1-sided 10 % | Joint 1-sided 20 % | Non-functional % |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for m in models:
            r = table[m].values()
            lines.append(f"| {LABEL.get(m, LABEL.get(re.sub(r'[0-9]+$', '', m), m))} | {len(table[m])} | "
                         f"{fmt([x['mean_coverage'] for x in r], pct=False)} | "
                         f"{fmt([x['within10_mean'] for x in r])} | {fmt([x['joint2s_10'] for x in r])} | "
                         f"{fmt([x['joint1s_5'] for x in r])} | {fmt([x['joint1s_10'] for x in r])} | "
                         f"{fmt([x['joint1s_20'] for x in r])} | {fmt([x['nonfunc'] for x in r], digits=2)} |")
        lines += ["", "Per-spec coverage (%):", "", "| Model | " + " | ".join(SPEC_NAMES) + " |",
                  "|---|" + "---|" * len(SPEC_NAMES)]
        for m in models:
            cov = np.array([x["coverage"] for x in table[m].values()]) * 100
            lines.append(f"| {m} | " + " | ".join(fmt(cov[:, i]) for i in range(6)) + " |")
        lines += ["", "Per-spec within-10 % (%):", "", "| Model | " + " | ".join(SPEC_NAMES) + " |",
                  "|---|" + "---|" * len(SPEC_NAMES)]
        for m in models:
            w = np.array([x["within10"] for x in table[m].values()])
            lines.append(f"| {m} | " + " | ".join(fmt(w[:, i]) for i in range(6)) + " |")

        comps = [(a, b) for i, a in enumerate(MAIN) for b in MAIN[i + 1:] if a in errs and b in errs]
        comps += [(m, "nn1") for m in MAIN if m in errs and "nn1" in errs]
        comps += [(m, "lstm") for m in ("lstm_T1", "dense_eq", "lstm_ordered") if m in errs and "lstm" in errs]
        if comps:
            lines += ["", "Paired comparisons on mean coverage (A − B, points). Pooled over all seeds and targets: "
                      "stratified bootstrap 95 % CI and Wilcoxon signed-rank p; 'A better' = seeds where A > B.", "",
                      "| A | B | Δ (A−B) | 95 % CI | p | A better in seeds |", "|---|---|---|---|---|---|"]
            stats = {}
            for a_, b_ in comps:
                s = paired(errs[a_], errs[b_], rng)
                stats[f"{a_}-{b_}"] = s
                lines.append(f"| {a_} | {b_} | {s['mean']:+.2f} | [{s['lo']:+.2f}, {s['hi']:+.2f}] | "
                             f"{s['p']:.2g} | {s['wins']}/{s['n_seeds']} |")
        else:
            stats = {}
        lines.append("")
        allout[split] = {"metrics": {m: table[m] for m in models}, "paired": stats}
    os.makedirs(RESULTS_DIR, exist_ok=True)
    md = os.path.join(RESULTS_DIR, f"report_{circuit}.md")
    open(md, "w", encoding="utf-8").write("\n".join(lines))
    json.dump(allout, open(os.path.join(RESULTS_DIR, f"metrics_{circuit}.json"), "w"))
    print(f"written {md}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--circuit", choices=["miller", "opamp", "both"], default="both")
    a = ap.parse_args()
    for c in (["miller", "opamp"] if a.circuit == "both" else [a.circuit]):
        report(c)


if __name__ == "__main__":
    main()
