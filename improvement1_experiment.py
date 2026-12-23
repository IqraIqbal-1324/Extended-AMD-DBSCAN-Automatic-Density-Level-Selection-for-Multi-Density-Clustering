"""
IMPROVEMENT #1 EXPERIMENT  -  automatic choice of the number of density levels N

Question: the AMD-DBSCAN paper counts the histogram peaks BY EYE to get N.
          Can we choose N automatically, and which method works best?

Methods compared (all feed the SAME Stage 1 / Stage 3 of AMD-DBSCAN):
  Single-Eps DBSCAN      plain DBSCAN (k=4, Eps at the knee)              [baseline]
  AMD N=1 (fixed)        no multi-density at all (ablation)
  AMD hist-peaks         smooth histogram + find_peaks                    [simple auto baseline]
  AMD KDE-peaks (log)    kernel density on log(k-dist) + find_peaks
  AMD GMM-BIC            Gaussian mixture, N chosen by BIC
  AMD Silhouette (ours)  K-means on log(k-dist), N chosen by silhouette   [Improvement #1]
  Oracle N               best N in 1..8 using true labels (UPPER BOUND, not a real method)

Data: 5 real benchmark sets (auto-downloaded) + 30 random synthetic multi-density sets.
Metric: ARI (Adjusted Rand Index).  Run:   python improvement1_experiment.py
Needs amd_dbscan.py in the same folder. Takes about 2 minutes. Writes:
  improvement1_results.csv   improvement1_summary.png
"""
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.stats import gaussian_kde, wilcoxon
from sklearn.mixture import GaussianMixture

from amd_dbscan import (sorted_distance_matrix, find_adaptive_k, candidate_eps_list,
                        multi_density_dbscan, single_dbscan_baseline, auto_count_peaks,
                        auto_count_levels_silhouette, load_benchmark, make_demo_data,
                        vnn, adjusted_rand_score)

warnings.filterwarnings("ignore")
NMAX = 8


# ---------------- synthetic multi-density generator (same idea as the authors') -------------
def gen_multidensity(seed, n_clusters=6, n_per=400, rmin=25, rmax=500, box=1500):
    """Uniform discs, equal number of points, radii spread log-uniformly in [rmin, rmax]."""
    rng = np.random.default_rng(seed)
    radii = np.exp(rng.uniform(np.log(rmin), np.log(rmax), n_clusters))
    centers = []
    while len(centers) < n_clusters:
        c = rng.uniform(-box, box, 2)
        i = len(centers)
        if all(np.linalg.norm(c - centers[j]) > radii[i] + radii[j] + 60 for j in range(i)):
            centers.append(c)
    pts, labs = [], []
    for i, (r, c) in enumerate(zip(radii, centers)):
        th = rng.uniform(0, 2 * np.pi, n_per)
        rad = rng.uniform(0, r, n_per)
        pts.append(np.c_[c[0] + rad * np.cos(th), c[1] + rad * np.sin(th)])
        labs.append(np.full(n_per, i))
    return np.vstack(pts), np.concatenate(labs)


# ---------------- alternative ways to choose N (baselines) ----------------
def n_kde(kd, prom=0.05):
    z = np.log(kd + 1e-12)
    grid = np.linspace(z.min(), z.max(), 400)
    d = gaussian_kde(z)(grid)
    p, _ = find_peaks(d, prominence=prom * d.max())
    return max(1, len(p))


def n_gmm_bic(kd):
    z = kd.reshape(-1, 1)
    best = None
    for n in range(1, NMAX + 1):
        b = GaussianMixture(n, random_state=0, n_init=2).fit(z).bic(z)
        if best is None or b < best[0]:
            best = (b, n)
    return best[1]


# ---------------- run one dataset ----------------
def run_dataset(name, group, X, y):
    sd = sorted_distance_matrix(X)
    k, _, _, _ = find_adaptive_k(X, sd, verbose=False)
    kd = sd[:, min(k, sd.shape[1] - 1)]

    ari_by_n = {}
    for N in range(1, NMAX + 1):
        eps, _ = candidate_eps_list(sd, k, n_levels=N, verbose=False)
        lab = multi_density_dbscan(X, eps, verbose=False)
        ari_by_n[N] = adjusted_rand_score(y, lab)

    lab_db, _ = single_dbscan_baseline(sd, X)
    n_hist, n_kd, n_gmm = auto_count_peaks(kd), n_kde(kd), n_gmm_bic(kd)
    n_sil = auto_count_levels_silhouette(kd)
    return {
        "dataset": name, "group": group, "n_points": len(X), "VNN": round(vnn(sd), 1), "k": k,
        "Single-Eps DBSCAN": adjusted_rand_score(y, lab_db),
        "AMD N=1 (fixed)": ari_by_n[1],
        "AMD hist-peaks": ari_by_n[n_hist], "N_hist": n_hist,
        "AMD KDE-peaks (log)": ari_by_n[n_kd], "N_kde": n_kd,
        "AMD GMM-BIC": ari_by_n[n_gmm], "N_gmm": n_gmm,
        "AMD Silhouette (ours)": ari_by_n[n_sil], "N_sil": n_sil,
        "Oracle N (upper bound)": max(ari_by_n.values()),
    }


METHOD_COLS = ["Single-Eps DBSCAN", "AMD N=1 (fixed)", "AMD hist-peaks", "AMD KDE-peaks (log)",
               "AMD GMM-BIC", "AMD Silhouette (ours)", "Oracle N (upper bound)"]


def main():
    rows = []
    print("Real benchmark datasets ...")
    for d in ["Aggregation", "Compound", "D31", "Flame", "R15"]:
        X, y = load_benchmark(d)
        rows.append(run_dataset(d, "real", X, y))
        print("  done", d)
    print("Demo discs ...")
    X, y = make_demo_data()
    rows.append(run_dataset("demo6", "synthetic-demo", X, y))
    print("30 random synthetic datasets (about 1 minute) ...")
    rng = np.random.default_rng(7)
    for s in range(100, 130):
        nc = int(rng.integers(4, 9))
        X, y = gen_multidensity(s, n_clusters=nc)
        rows.append(run_dataset(f"syn{s}_c{nc}", "synthetic", X, y))

    df = pd.DataFrame(rows)
    df.to_csv("improvement1_results.csv", index=False)

    print("\n================ MEAN ARI (higher is better) ================")
    summ = df.groupby("group")[METHOD_COLS].mean().round(3)
    print(summ.T.to_string())

    print("\n================ Silhouette (ours) vs others, paired =================")
    for g in ["real", "synthetic"]:
        d = df[df.group == g]
        for other in ["AMD hist-peaks", "Single-Eps DBSCAN"]:
            a, b = d["AMD Silhouette (ours)"].to_numpy(), d[other].to_numpy()
            w = (a > b + 1e-9).sum(); l = (a < b - 1e-9).sum(); t = len(a) - w - l
            msg = f"{g:<10} ours vs {other:<20} wins={w:<2} ties={t:<2} losses={l:<2}"
            if len(a) >= 10:
                msg += f"  Wilcoxon p(two-sided)={wilcoxon(a, b).pvalue:.4f}"
            print(msg)

    # ---- figure
    fig, ax = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for a, g, title in [(ax[0], "real", "5 real benchmark datasets"),
                        (ax[1], "synthetic", "30 synthetic multi-density datasets")]:
        vals = summ.loc[g, METHOD_COLS]
        colors = ["#999999", "#bbbbbb", "#6baed6", "#6baed6", "#6baed6", "#d62728", "#2ca02c"]
        a.bar(range(len(vals)), vals.values, color=colors)
        a.set_xticks(range(len(vals)))
        a.set_xticklabels([c.replace(" (", "\n(") for c in METHOD_COLS], rotation=60, ha="right", fontsize=8)
        a.set_title(title)
        a.set_ylabel("mean ARI")
        for i, v in enumerate(vals.values):
            a.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    plt.tight_layout()
    plt.savefig("improvement1_summary.png", dpi=130)
    print("\nSaved: improvement1_results.csv, improvement1_summary.png")


if __name__ == "__main__":
    main()
