"""
IMPROVEMENT #3 EXPERIMENT - fair benchmark, ablation and failure analysis
=========================================================================
Compares our AMD-DBSCAN (Improvement 1 auto-N + Stage-1 guard) against:
  DBSCAN (k=4 knee)        the usual quick DBSCAN
  DBSCAN grid (oracle)     best of 15 (Eps, MinPts) pairs, chosen USING the true labels
  HDBSCAN default / grid   min_cluster_size=5  /  best of {5,10,20,40} (oracle)
  OPTICS default / grid    min_samples=5, xi=0.05  /  best of min_samples {5,10,20} x xi {.01,.03,.05,.1,.2} (oracle)
  AMD-paper-auto           AMD-DBSCAN with automatic histogram peak counting (paper's idea, automated)
  AMD-Ours                 AMD-DBSCAN + silhouette auto-N + Stage-1 guard          [no tuning, no labels]
'(oracle)' rows peek at the labels, so they are UPPER BOUNDS for tuned baselines. If an untuned
method matches them, that is a strong result; if not, we report it honestly.

ABLATION (what each part contributes):  k=4 fixed | adaptive k | adaptive k + guard | N=1 (no layering)

Data: 5 real benchmarks (downloaded from the authors' repo; skipped if offline) +
      30 FRESH synthetic multi-density sets (seeds 400-429: never used for any tuning).
Run:  python improvement3_experiment.py          (about 8-12 minutes; safe to re-run: finished datasets are skipped)
Writes: improvement3_results.csv, improvement3_summary.png
"""
import os, sys, time, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from sklearn.cluster import DBSCAN, OPTICS, HDBSCAN, cluster_optics_xi
from sklearn.metrics import adjusted_rand_score as ARI, normalized_mutual_info_score as NMI

from amd_dbscan import (sorted_distance_matrix, find_adaptive_k, candidate_eps_list, multi_density_dbscan,
                        single_dbscan_baseline, guard_k, vnn, load_benchmark)
from improvement1_experiment import gen_multidensity

warnings.filterwarnings("ignore")
OUT = "improvement3_results.csv"
SEEDS = range(400, 430)
REAL = ["Aggregation", "Compound", "D31", "Flame", "R15"]


def timed(fn):
    t = time.perf_counter(); r = fn(); return r, time.perf_counter() - t


def noise(lab):
    return float((lab == -1).mean())


def run_dataset(name, group, X, y):
    row = {"dataset": name, "group": group, "n": len(X)}
    sd = sorted_distance_matrix(X)
    row["VNN"] = round(vnn(sd), 1)

    def rec(key, lab, t=np.nan):
        row[f"{key}|ARI"] = ARI(y, lab); row[f"{key}|NMI"] = NMI(y, lab)
        row[f"{key}|noise"] = noise(lab); row[f"{key}|time"] = t

    # ---- baselines with default settings
    (lab, _), t = timed(lambda: single_dbscan_baseline(sd, X)); rec("DBSCAN (k=4 knee)", lab, t)
    lab, t = timed(lambda: HDBSCAN(min_cluster_size=5).fit_predict(X)); rec("HDBSCAN default", lab, t)
    lab, t = timed(lambda: OPTICS(min_samples=5, xi=0.05).fit_predict(X)); rec("OPTICS default", lab, t)

    # ---- oracle grids (use labels -> upper bound)
    kd4 = np.sort(sd[:, 4])
    best = None
    for q in (0.5, 0.7, 0.8, 0.9, 0.95):
        for mp in (4, 8, 16):
            lab = DBSCAN(eps=max(np.quantile(kd4, q), 1e-9), min_samples=mp).fit_predict(X)
            a = ARI(y, lab)
            if best is None or a > best[0]: best = (a, lab)
    rec("DBSCAN grid (oracle)", best[1])
    best = None
    for mcs in (5, 10, 20, 40):
        lab = HDBSCAN(min_cluster_size=mcs).fit_predict(X); a = ARI(y, lab)
        if best is None or a > best[0]: best = (a, lab)
    rec("HDBSCAN grid (oracle)", best[1])
    best = None
    for ms in (5, 10, 20):
        opt = OPTICS(min_samples=ms).fit(X)          # ordering computed once per min_samples
        for xi in (0.01, 0.03, 0.05, 0.1, 0.2):
            lab, _ = cluster_optics_xi(reachability=opt.reachability_, predecessor=opt.predecessor_,
                                       ordering=opt.ordering_, min_samples=ms, xi=xi)
            a = ARI(y, lab)
            if best is None or a > best[0]: best = (a, lab)
    rec("OPTICS grid (oracle)", best[1])

    # ---- AMD variants (Stage 1 once, then each variant)
    try:
        (k, _, _, _), t1 = timed(lambda: find_adaptive_k(X, sd, verbose=False))
    except RuntimeError:
        row["stage1_failed"] = 1
        return row
    row["stage1_failed"] = 0; row["k"] = k; row["k_guarded"] = guard_k(k, len(X))

    def amd(kk, method="silhouette", n_levels=None):
        def go():
            eps, _ = candidate_eps_list(sd, kk, n_levels=n_levels, auto=n_levels is None, method=method, verbose=False)
            return multi_density_dbscan(X, eps, verbose=False)
        lab, t = timed(go); return lab, t + t1

    lab, t = amd(k, "hist");                       rec("AMD paper-auto (hist, no guard)", lab, t)
    lab, t = amd(k, "silhouette");                 rec("AMD-Ours no guard", lab, t)
    lab, t = amd(guard_k(k, len(X)), "silhouette"); rec("AMD-Ours (final)", lab, t)
    # ablations
    lab, t = amd(4, "silhouette");                 rec("ABL k=4 fixed", lab, t)
    lab, t = amd(guard_k(k, len(X)), n_levels=1);  rec("ABL N=1 (no layering)", lab, t)
    return row


def load_done():
    return pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame()


def append(row):
    df = load_done()
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(OUT, index=False)


def collect():
    done = set(load_done().get("dataset", []))
    for d in REAL:
        if d in done: continue
        try:
            X, y = load_benchmark(d)
        except Exception as e:
            print("  skipped (download failed):", d); continue
        append(run_dataset(d, "real", X, y)); print("  done", d, flush=True)
    rng = np.random.default_rng(23)
    for s in SEEDS:
        nc = int(rng.integers(4, 9)); nm = f"syn{s}_c{nc}"
        if nm in done: continue
        X, y = gen_multidensity(s, n_clusters=nc)
        append(run_dataset(nm, "synthetic", X, y)); print("  done", nm, flush=True)


def paired(a, b):
    m = ~(np.isnan(a) | np.isnan(b)); a, b = a[m], b[m]
    w = int((a > b + 1e-9).sum()); l = int((a < b - 1e-9).sum())
    p = wilcoxon(a, b).pvalue if (w + l) > 0 and len(a) >= 10 else float("nan")
    return w, len(a) - w - l, l, p


def report():
    df = load_done()
    methods = [c[:-4] for c in df.columns if c.endswith("|ARI")]
    ours = "AMD-Ours (final)"
    pd.set_option("display.width", 220)
    for g in ("real", "synthetic"):
        d = df[df.group == g]
        if d.empty: continue
        print(f"\n===== {g.upper()} ({len(d)} datasets): mean ARI / NMI / noise% / time(s) =====")
        t = pd.DataFrame({"ARI": [d[f"{m}|ARI"].mean() for m in methods], "NMI": [d[f"{m}|NMI"].mean() for m in methods],
                          "noise%": [100 * d[f"{m}|noise"].mean() for m in methods], "time_s": [d[f"{m}|time"].mean() for m in methods]},
                         index=methods).round(3)
        print(t.to_string())
        print(f"\n  paired, {ours} vs:")
        for m in methods:
            if m == ours: continue
            w, ti, l, p = paired(d[f"{ours}|ARI"].to_numpy(), d[f"{m}|ARI"].to_numpy())
            print(f"    {m:<34} wins={w:<2} ties={ti:<2} losses={l:<2} Wilcoxon p={p:.4f}")
    s = df[(df.group == "synthetic") & (df.get("stage1_failed", 0) == 0)].copy()
    if len(s):
        print("\n===== SYNTHETIC: mean ARI by density difference (VNN) =====")
        s["VNN bin"] = pd.cut(s["VNN"], [0, 100, 300, 1e9], labels=["<=100", "100-300", ">300"])
        cols = ["DBSCAN (k=4 knee)", "DBSCAN grid (oracle)", "HDBSCAN grid (oracle)", "OPTICS grid (oracle)", ours]
        print(s.groupby("VNN bin", observed=True)[[f"{c}|ARI" for c in cols]].mean().round(3).assign(n=s.groupby("VNN bin", observed=True).size()).to_string())
    print("\nStage 1 failures (no stable cluster count):", int(df.get("stage1_failed", pd.Series([0])).fillna(0).sum()), "of", len(df))
    return df, methods


def figure(df, methods):
    show = ["DBSCAN (k=4 knee)", "DBSCAN grid (oracle)", "HDBSCAN default", "HDBSCAN grid (oracle)",
            "OPTICS default", "OPTICS grid (oracle)", "AMD paper-auto (hist, no guard)", "AMD-Ours (final)"]
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.5))
    for a, g in zip(ax[:2], ["real", "synthetic"]):
        d = df[df.group == g]
        if d.empty: continue
        v = [d[f"{m}|ARI"].mean() for m in show]
        a.bar(range(len(show)), v, color=["#999"] * 6 + ["#6baed6", "#d62728"])
        a.set_xticks(range(len(show))); a.set_xticklabels([m.replace(" (", "\n(") for m in show], rotation=65, ha="right", fontsize=7)
        a.set_title(f"mean ARI - {g} ({len(d)} datasets)"); a.set_ylim(0, 1)
        for i, x in enumerate(v): a.text(i, x + .01, f"{x:.2f}", ha="center", fontsize=7)
    tm = ["DBSCAN (k=4 knee)", "HDBSCAN default", "OPTICS default", "AMD-Ours (final)"]
    d = df[df.group == "synthetic"]
    ax[2].bar(range(len(tm)), [d[f"{m}|time"].mean() for m in tm], color=["#999", "#999", "#999", "#d62728"])
    ax[2].set_xticks(range(len(tm))); ax[2].set_xticklabels(tm, rotation=30, ha="right", fontsize=8)
    ax[2].set_ylabel("seconds (default settings, no grid)"); ax[2].set_title("runtime, synthetic")
    plt.tight_layout(); plt.savefig("improvement3_summary.png", dpi=130)


if __name__ == "__main__":
    collect()
    df, methods = report()
    figure(df, methods)
    print("\nSaved: improvement3_results.csv, improvement3_summary.png")
