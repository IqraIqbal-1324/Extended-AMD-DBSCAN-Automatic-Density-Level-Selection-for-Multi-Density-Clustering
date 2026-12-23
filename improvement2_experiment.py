"""
IMPROVEMENT #2 EXPERIMENT - high-dimensional and mixed-type data
Run:  python improvement2_experiment.py            (about 2-3 minutes)
Needs amd_dbscan.py and improvement2.py in the same folder. Internet is only needed
for Part C (real mixed datasets from OpenML); if it fails, Part C is skipped.
Optional: pip install umap-learn   (adds an AMD+UMAP column to Part A)
Writes: improvement2_partA.csv, improvement2_partB.csv, improvement2_partC.csv, improvement2_summary.png
"""
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from sklearn.datasets import load_wine, load_breast_cancer, load_digits
from sklearn.metrics import adjusted_rand_score as ARI, normalized_mutual_info_score as NMI
from sklearn.preprocessing import StandardScaler
from amd_dbscan import pairwise_distances
from improvement2 import (gower_matrix, onehot_euclid, reduce_pca, reduce_umap,
                          distance_contrast, single_dbscan_D, safe_amd)

warnings.filterwarnings("ignore")
nan = float("nan")
SEEDS_A, SEEDS_B = 5, 10   # datasets per dimension (Part A) and per q-setting (Part B)


def score(y, lab):
    return (ARI(y, lab), NMI(y, lab)) if lab is not None else (nan, nan)


# ============================ PART A: high-dimensional ============================
def gen_hd(seed, d, n_clusters=5, n_per=250):
    """Gaussian blobs in d dimensions with DIFFERENT spreads (= different densities)."""
    rng = np.random.default_rng(seed)
    sig = np.exp(rng.uniform(np.log(0.5), np.log(3.0), n_clusters))
    cen = rng.uniform(-12, 12, (n_clusters, d))
    X = np.vstack([cen[i] + rng.normal(0, sig[i], (n_per, d)) for i in range(n_clusters)])
    y = np.repeat(np.arange(n_clusters), n_per)
    return X, y


def part_a():
    sets = []
    for nm, loader in [("Wine(13d)", load_wine), ("BreastCancer(30d)", load_breast_cancer)]:
        d = loader(); sets.append((nm, d.data, d.target))
    dg = load_digits(); rng = np.random.default_rng(0)
    idx = rng.choice(len(dg.data), 1000, replace=False)
    sets.append(("Digits(64d,n=1000)", dg.data[idx], dg.target[idx]))
    for dim in (10, 30, 60, 100):
        for s in range(SEEDS_A):
            X, y = gen_hd(300 + s, dim)
            sets.append((f"synHD_d{dim}_s{s}", X, y))
    have_umap = reduce_umap(np.random.rand(30, 5), 2) is not None
    rows = []
    for nm, X, y in sets:
        Xs = StandardScaler().fit_transform(X)
        r = {"dataset": nm, "dim": X.shape[1], "n": len(X), "contrast_raw": distance_contrast(Xs)}
        Dr = pairwise_distances(Xs)
        r["Single DBSCAN (raw)"] = score(y, single_dbscan_D(Dr))[0]
        r["AMD (raw)"] = score(y, safe_amd(Xs))[0]
        Xp, nc = reduce_pca(X)
        r["pca_dims"] = nc; r["contrast_pca"] = distance_contrast(Xp)
        r["Single DBSCAN (PCA)"] = score(y, single_dbscan_D(pairwise_distances(Xp)))[0]
        r["AMD+PCA (ours)"] = score(y, safe_amd(Xp))[0]
        if have_umap:
            Xu = reduce_umap(X)
            r["AMD+UMAP (ours)"] = score(y, safe_amd(Xu))[0]
        rows.append(r); print("  A done", nm, flush=True)
    return pd.DataFrame(rows)


# ============================ PART B: mixed-type synthetic ============================
def gen_mixed(seed, q, n_clusters=4, n_per=300, p_num=4, p_cat=8, n_levels=4):
    """Numeric part: Gaussian blobs with different spreads (multi-density).
    Categorical part: each cluster has a favourite category per column, chosen with
    probability q, otherwise a random category. q small = weakly informative categories."""
    rng = np.random.default_rng(seed)
    sig = np.exp(rng.uniform(np.log(0.4), np.log(2.0), n_clusters))
    cen = rng.uniform(-8, 8, (n_clusters, p_num))
    fav = rng.integers(0, n_levels, (n_clusters, p_cat))
    Xn, Xc, y = [], [], []
    for i in range(n_clusters):
        Xn.append(cen[i] + rng.normal(0, sig[i], (n_per, p_num)))
        c = np.where(rng.random((n_per, p_cat)) < q, fav[i], rng.integers(0, n_levels, (n_per, p_cat)))
        Xc.append(c); y += [i] * n_per
    return np.vstack(Xn), np.vstack(Xc), np.array(y)


def run_mixed(Xn, Xc, y):
    r = {}
    r["Single DBSCAN (Gower)"] = score(y, single_dbscan_D(gower_matrix(Xn, Xc)))[0]
    r["AMD+one-hot"] = score(y, safe_amd(X=onehot_euclid(Xn, Xc)))[0]
    r["AMD+Gower"] = score(y, safe_amd(D=gower_matrix(Xn, Xc)))[0]
    r["AMD+balanced Gower (ours)"] = score(y, safe_amd(D=gower_matrix(Xn, Xc, balanced=True)))[0]
    return r


def part_b():
    rows = []
    for q in (0.2, 0.4, 0.6, 0.8):
        for s in range(SEEDS_B):
            Xn, Xc, y = gen_mixed(500 + s, q)
            r = {"dataset": f"mixed_q{q}_s{s}", "q": q}; r.update(run_mixed(Xn, Xc, y)); rows.append(r)
        print("  B done q =", q, flush=True)
    return pd.DataFrame(rows)


# ============================ PART C: real mixed datasets (OpenML) ============================
def part_c():
    from sklearn.datasets import fetch_openml
    rows = []
    for name in ["credit-g", "australian", "heart-h"]:
        try:
            ds = fetch_openml(name, as_frame=True, parser="auto")
            df, yy = ds.data.copy(), ds.target
            keep = df.notna().all(axis=1); df, yy = df[keep], yy[keep]
            if len(df) > 1000:
                s = np.random.default_rng(0).choice(len(df), 1000, replace=False); df, yy = df.iloc[s], yy.iloc[s]
            num = df.select_dtypes(include=[np.number]).to_numpy(float)
            cat_df = df.select_dtypes(exclude=[np.number])
            cat = np.column_stack([pd.factorize(cat_df[c])[0] for c in cat_df.columns]) if cat_df.shape[1] else None
            if num.shape[1] == 0 or cat is None:
                print("  C skipped (not mixed):", name); continue
            y = pd.factorize(yy)[0]
            r = {"dataset": name, "n": len(df), "p_num": num.shape[1], "p_cat": cat.shape[1]}
            r.update(run_mixed(num, cat, y)); rows.append(r); print("  C done", name, flush=True)
        except Exception as e:
            print("  C skipped", name, "->", type(e).__name__)
    return pd.DataFrame(rows)


def paired(df, a, b, label):
    x, z = df[a].to_numpy(), df[b].to_numpy()
    m = ~(np.isnan(x) | np.isnan(z)); x, z = x[m], z[m]
    w = int((x > z + 1e-9).sum()); l = int((x < z - 1e-9).sum())
    p = wilcoxon(x, z).pvalue if (w + l) > 0 and len(x) >= 6 else float("nan")
    print(f"  {label:<46} wins={w:<2} ties={len(x)-w-l:<2} losses={l:<2} p={p:.4f}")


def main():
    print("PART A: high-dimensional ...")
    A = part_a(); A.to_csv("improvement2_partA.csv", index=False)
    print("PART B: mixed-type synthetic ...")
    B = part_b(); B.to_csv("improvement2_partB.csv", index=False)
    print("PART C: real mixed datasets (needs internet) ...")
    try:
        C = part_c()
    except Exception as e:
        print("  Part C skipped:", e); C = pd.DataFrame()
    C.to_csv("improvement2_partC.csv", index=False)

    pd.set_option("display.width", 200)
    print("\n===== PART A: ARI (higher is better) =====")
    print(A.round(3).to_string(index=False))
    hd = A[A.dataset.str.startswith("synHD")].copy(); hd["dim"] = hd["dim"].astype(int)
    print("\nsynthetic HD, mean ARI by dimension:")
    print(hd.groupby("dim")[[c for c in A.columns if c.startswith(("Single", "AMD", "contrast"))]].mean().round(3).to_string())
    print("\npaired (all Part A datasets):")
    paired(A, "AMD+PCA (ours)", "AMD (raw)", "AMD+PCA vs AMD raw")
    paired(A, "AMD+PCA (ours)", "Single DBSCAN (raw)", "AMD+PCA vs Single DBSCAN raw")
    print("\n===== PART B: mean ARI by q (category informativeness) =====")
    cols = [c for c in B.columns if c not in ("dataset", "q")]
    print(B.groupby("q")[cols].mean().round(3).to_string())
    print("\npaired (all Part B datasets):")
    paired(B, "AMD+balanced Gower (ours)", "AMD+Gower", "balanced Gower vs plain Gower")
    paired(B, "AMD+balanced Gower (ours)", "AMD+one-hot", "balanced Gower vs one-hot Euclid")
    paired(B, "AMD+balanced Gower (ours)", "Single DBSCAN (Gower)", "AMD+balanced Gower vs Single DBSCAN(Gower)")
    if len(C):
        print("\n===== PART C: real mixed datasets, ARI vs class label =====")
        print(C.round(3).to_string(index=False))

    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    mc = ["AMD (raw)", "AMD+PCA (ours)"] + (["AMD+UMAP (ours)"] if "AMD+UMAP (ours)" in hd else [])
    g = hd.groupby("dim")
    for c in ["Single DBSCAN (raw)"] + mc:
        ax[0].plot(g[c].mean().index, g[c].mean().values, marker="o", label=c)
    ax[0].set_xlabel("number of dimensions"); ax[0].set_ylabel("mean ARI"); ax[0].set_title("Part A: synthetic multi-density, d = 10..100")
    ax[0].legend(fontsize=8)
    gb = B.groupby("q")
    for c in cols:
        ax[1].plot(gb[c].mean().index, gb[c].mean().values, marker="o", label=c)
    ax[1].set_xlabel("q = how informative the categorical columns are"); ax[1].set_ylabel("mean ARI")
    ax[1].set_title("Part B: mixed numeric + categorical"); ax[1].legend(fontsize=8)
    plt.tight_layout(); plt.savefig("improvement2_summary.png", dpi=130)
    print("\nSaved: improvement2_partA.csv, improvement2_partB.csv, improvement2_partC.csv, improvement2_summary.png")


if __name__ == "__main__":
    main()
