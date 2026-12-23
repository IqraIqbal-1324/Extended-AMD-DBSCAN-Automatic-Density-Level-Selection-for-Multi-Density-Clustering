"""
ANALYSIS 2 - how fragile is the method?   (robustness / sensitivity)
====================================================================
Part 1  Silhouette threshold and N_max.  Our auto-N rule has two settings: a threshold (0.5) below which
        we say 'one density level', and N_max = 8. They were chosen on synthetic seeds 100-129.
        Here we sweep them on data never used for that choice (synthetic seeds 400-429 + the 5 real
        benchmarks) and compare with two 'dumb' baselines: ALWAYS N=2 and ALWAYS N=3.
        If 'always N=2' is as good as our rule, the silhouette step adds nothing - we want to know.
Part 2  UMAP randomness.  UMAP is stochastic. For the high-dimensional data of Improvement 2 we run
        AMD+UMAP with 5 different random seeds and report mean +- std, so a lucky seed cannot fool us.
        (skipped automatically if umap-learn is not installed:  pip install umap-learn)

Run:  python analysis2_sensitivity.py       (about 6-10 minutes; safe to re-run)
Needs: amd_dbscan.py, improvement1_experiment.py, improvement2.py, improvement2_experiment.py
Writes: analysis2_part1.csv, analysis2_part2.csv, analysis2_summary.png
"""
import os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score as ARI
from sklearn.preprocessing import StandardScaler

from amd_dbscan import (sorted_distance_matrix, find_adaptive_k, guard_k, candidate_eps_list,
                        multi_density_dbscan, load_benchmark)
from improvement1_experiment import gen_multidensity
from improvement2 import reduce_pca, reduce_umap, safe_amd
from improvement2_experiment import gen_hd
from sklearn.datasets import load_wine, load_breast_cancer, load_digits

warnings.filterwarnings("ignore")
THRESH = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
NMAXS = [3, 4, 6, 8]
P1 = "analysis2_part1.csv"


# ------------------------------------------------------------------ Part 1
def one_dataset(name, group, X, y):
    sd = sorted_distance_matrix(X); n = len(X)
    k, _, _, _ = find_adaptive_k(X, sd, verbose=False)
    k = guard_k(k, n)
    kd = sd[:, min(k, n - 1)]
    z = np.log(kd + 1e-12).reshape(-1, 1)
    row = {"dataset": name, "group": group}
    for N in range(1, 9):
        eps, _ = candidate_eps_list(sd, k, n_levels=N, verbose=False)
        row[f"ARI_N{N}"] = ARI(y, multi_density_dbscan(X, eps, verbose=False))
    for K in range(2, 9):      # silhouette of K-means with K groups (same settings as amd_dbscan.py)
        lab = KMeans(n_clusters=K, n_init=5, random_state=0).fit_predict(z)
        row[f"sil_K{K}"] = silhouette_score(z, lab) if len(set(lab)) > 1 else -1.0
    return row


def part1():
    done = pd.read_csv(P1) if os.path.exists(P1) else pd.DataFrame()
    have = set(done.get("dataset", []))
    rows = [] if done.empty else done.to_dict("records")

    def add(r):
        rows.append(r); pd.DataFrame(rows).to_csv(P1, index=False)

    for d in ["Aggregation", "Compound", "D31", "Flame", "R15"]:
        if d in have: continue
        try:
            X, y = load_benchmark(d)
        except Exception:
            print("  skipped (download failed):", d); continue
        add(one_dataset(d, "real", X, y)); print("  done", d, flush=True)
    rng = np.random.default_rng(23)
    for s in range(400, 430):
        nc = int(rng.integers(4, 9)); nm = f"syn{s}_c{nc}"
        if nm in have: continue
        X, y = gen_multidensity(s, n_clusters=nc)
        add(one_dataset(nm, "synthetic", X, y)); print("  done", nm, flush=True)
    return pd.DataFrame(rows)


def chosen_n(row, thr, nmax=8):
    ks = list(range(2, nmax + 1))
    sc = [row[f"sil_K{K}"] for K in ks]
    j = int(np.argmax(sc))
    return ks[j] if sc[j] >= thr else 1


def report1(df):
    out = {}
    print("\n===== PART 1: mean ARI when the silhouette threshold / N_max change =====")
    for g in ("real", "synthetic"):
        d = df[df.group == g]
        if d.empty: continue
        print(f"\n--- {g} ({len(d)} datasets) ---")
        tab = {}
        for t in THRESH:
            tab[f"threshold={t}"] = np.mean([r[f"ARI_N{chosen_n(r, t)}"] for _, r in d.iterrows()])
        for nm in NMAXS:
            tab[f"N_max={nm} (thr 0.5)"] = np.mean([r[f"ARI_N{chosen_n(r, 0.5, nm)}"] for _, r in d.iterrows()])
        tab["ALWAYS N=1"] = d["ARI_N1"].mean()
        tab["ALWAYS N=2"] = d["ARI_N2"].mean()
        tab["ALWAYS N=3"] = d["ARI_N3"].mean()
        tab["Oracle N (uses labels)"] = d[[f"ARI_N{i}" for i in range(1, 9)]].max(axis=1).mean()
        s = pd.Series(tab).round(3); print(s.to_string()); out[g] = s
        ours = np.array([r[f"ARI_N{chosen_n(r, 0.5)}"] for _, r in d.iterrows()])
        for nm, col in [("ALWAYS N=2", "ARI_N2"), ("ALWAYS N=3", "ARI_N3")]:
            b = d[col].to_numpy(); w = int((ours > b + 1e-9).sum()); l = int((ours < b - 1e-9).sum())
            p = wilcoxon(ours, b).pvalue if (w + l) > 0 and len(d) >= 10 else float("nan")
            print(f"  ours (thr 0.5) vs {nm}: wins={w} ties={len(d)-w-l} losses={l} p={p:.4f}")
        thr_vals = [tab[f"threshold={t}"] for t in THRESH]
        print(f"  spread across thresholds 0.3-0.8: min={min(thr_vals):.3f} max={max(thr_vals):.3f}")
    return out


# ------------------------------------------------------------------ Part 2
def part2(seeds=(0, 1, 2, 3, 4)):
    if reduce_umap(np.random.rand(30, 5), 2) is None:
        print("\nPART 2 skipped: umap-learn not installed (pip install umap-learn)"); return pd.DataFrame()
    sets = []
    for nm, ld in [("Wine(13d)", load_wine), ("BreastCancer(30d)", load_breast_cancer)]:
        dd = ld(); sets.append((nm, dd.data, dd.target))
    dg = load_digits(); idx = np.random.default_rng(0).choice(len(dg.data), 1000, replace=False)
    sets.append(("Digits(64d,n=1000)", dg.data[idx], dg.target[idx]))
    for dim in (10, 30, 60, 100):
        for s in range(5):
            X, y = gen_hd(300 + s, dim); sets.append((f"synHD_d{dim}_s{s}", X, y))
    rows = []
    for nm, X, y in sets:
        Xs = StandardScaler().fit_transform(X)
        r = {"dataset": nm, "dim": X.shape[1]}
        lab = safe_amd(Xs); r["AMD raw"] = ARI(y, lab) if lab is not None else 0.0
        Xp, _ = reduce_pca(X); lab = safe_amd(Xp); r["AMD+PCA"] = ARI(y, lab) if lab is not None else 0.0
        u = []
        for sd_ in seeds:
            lab = safe_amd(reduce_umap(X, seed=sd_)); u.append(ARI(y, lab) if lab is not None else 0.0)
        r["UMAP mean"] = float(np.mean(u)); r["UMAP std"] = float(np.std(u)); r["UMAP min"] = float(np.min(u)); r["UMAP max"] = float(np.max(u))
        rows.append(r); print("  umap done", nm, flush=True)
    df = pd.DataFrame(rows); df.to_csv("analysis2_part2.csv", index=False)
    print("\n===== PART 2: AMD+UMAP over 5 random seeds =====")
    pd.set_option("display.width", 200)
    print(df.round(3).to_string(index=False))
    print("\nmean over datasets:", df[["AMD raw", "AMD+PCA", "UMAP mean"]].mean().round(3).to_dict(),
          "| average std over seeds:", round(df["UMAP std"].mean(), 3))
    real = df[df.dataset.str.contains(r"\(")]
    print("real data (mean+-std):", {r.dataset: f"{r['UMAP mean']:.2f}+-{r['UMAP std']:.2f}" for _, r in real.iterrows()})
    a, b = df["UMAP mean"].to_numpy(), df["AMD+PCA"].to_numpy()
    w = int((a > b + 1e-9).sum()); l = int((a < b - 1e-9).sum())
    print(f"UMAP(mean of 5 seeds) vs PCA: wins={w} ties={len(a)-w-l} losses={l} p={wilcoxon(a, b).pvalue:.4f}")
    return df


def figure(df1, df2):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    for g, c in [("real", "#d62728"), ("synthetic", "#1f77b4")]:
        d = df1[df1.group == g]
        if d.empty: continue
        ys = [np.mean([r[f"ARI_N{chosen_n(r, t)}"] for _, r in d.iterrows()]) for t in THRESH]
        ax[0].plot(THRESH, ys, marker="o", color=c, label=f"{g}: silhouette rule")
        ax[0].axhline(d["ARI_N2"].mean(), color=c, ls="--", lw=1, label=f"{g}: always N=2")
        ax[0].axhline(d[[f"ARI_N{i}" for i in range(1, 9)]].max(axis=1).mean(), color=c, ls=":", lw=1, label=f"{g}: oracle N")
    ax[0].set_xlabel("silhouette threshold"); ax[0].set_ylabel("mean ARI"); ax[0].set_ylim(0, 1.02)
    ax[0].set_title("Part 1: sensitivity to the threshold"); ax[0].legend(fontsize=7)
    if len(df2):
        x = np.arange(len(df2))
        ax[1].errorbar(x, df2["UMAP mean"], yerr=df2["UMAP std"], fmt="o", capsize=2, label="AMD+UMAP (5 seeds)")
        ax[1].plot(x, df2["AMD+PCA"], "s", ms=4, label="AMD+PCA"); ax[1].plot(x, df2["AMD raw"], "^", ms=4, label="AMD raw")
        ax[1].set_xticks(x); ax[1].set_xticklabels(df2["dataset"], rotation=90, fontsize=6)
        ax[1].set_ylabel("ARI"); ax[1].set_title("Part 2: UMAP over random seeds"); ax[1].legend(fontsize=8)
    else:
        ax[1].text(0.5, 0.5, "Part 2 skipped\n(umap-learn not installed)", ha="center"); ax[1].axis("off")
    plt.tight_layout(); plt.savefig("analysis2_summary.png", dpi=130)


if __name__ == "__main__":
    print("PART 1: threshold / N_max sweep ...")
    d1 = part1(); report1(d1)
    print("\nPART 2: UMAP seeds ...")
    d2 = part2()
    figure(d1, d2); print("\nSaved: analysis2_part1.csv, analysis2_part2.csv, analysis2_summary.png")
