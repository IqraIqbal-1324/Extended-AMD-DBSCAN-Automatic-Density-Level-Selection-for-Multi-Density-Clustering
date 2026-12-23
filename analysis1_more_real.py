"""
ANALYSIS 1 - more real datasets, so the main claim rests on more than 5 benchmarks
==================================================================================
Runs the SAME comparison as improvement3_experiment.py (our AMD-DBSCAN vs DBSCAN / HDBSCAN / OPTICS,
default and label-tuned 'oracle' grids, plus ablations) on a larger collection of REAL data:
  * the 5 original 2-D benchmarks   (Aggregation, Compound, D31, Flame, R15)       [download]
  * 3 more 2-D benchmarks           (Spiral, Jain, Pathbased)                     [download]
  * 4 tabular sets bundled with scikit-learn (Iris, Wine, Breast Cancer, Digits)   [offline]
  * up to 9 tabular UCI sets from OpenML (Glass, Vehicle, Ionosphere, Banknote, Seeds, Diabetes,
    Segment, Yeast, ILPD)                                                          [download]
Any dataset that cannot be downloaded is skipped and printed; the others still run.
Tabular data: standardised; if more than 10 columns, PCA to 90% variance first (Improvement 2);
more than 1200 rows -> random sample of 1200 (the method builds an n x n distance matrix).
CAUTION: class labels of tabular UCI data are often NOT density clusters, so ARI is low for every
method. The comparison between methods is what matters, not the absolute number.

Run:  python analysis1_more_real.py        (about 10-15 minutes; safe to re-run, finished sets are skipped)
Needs: amd_dbscan.py, improvement1_experiment.py, improvement2.py, improvement3_experiment.py
Writes: analysis1_results.csv, analysis1_summary.png
"""
import os, urllib.request, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris, load_wine, load_breast_cancer, load_digits
from sklearn.preprocessing import StandardScaler

from amd_dbscan import load_benchmark
from improvement2 import reduce_pca
from improvement3_experiment import run_dataset, paired

warnings.filterwarnings("ignore")
OUT = "analysis1_results.csv"
MAXN = 1200
FRANTI = "https://cs.joensuu.fi/sipu/datasets/{}.txt"
OPENML = [(41, "Glass"), (54, "Vehicle"), (59, "Ionosphere"), (1462, "Banknote"), (1499, "Seeds"),
          (37, "Diabetes"), (36, "Segment"), (181, "Yeast"), (1480, "ILPD")]


def prep(X, y, seed=0):
    X = np.asarray(X, float); y = np.asarray(y)
    if len(X) > MAXN:
        idx = np.random.default_rng(seed).choice(len(X), MAXN, replace=False); X, y = X[idx], y[idx]
    if X.shape[1] > 10:
        X, _ = reduce_pca(X)
    else:
        X = StandardScaler().fit_transform(X)
    return X, y


def tabular_sets():
    for nm, ld in [("Iris", load_iris), ("Wine", load_wine), ("BreastCancer", load_breast_cancer), ("Digits", load_digits)]:
        d = ld(); yield nm, "real-tab", lambda d=d: prep(d.data, d.target)
    from sklearn.datasets import fetch_openml
    for did, nm in OPENML:
        def get(did=did):
            ds = fetch_openml(data_id=did, as_frame=True, parser="auto")
            df, yy = ds.data.select_dtypes(include=[np.number]).copy(), ds.target
            ok = df.notna().all(axis=1).to_numpy(); df, yy = df[ok], yy[ok]
            if df.shape[1] < 2 or pd.Series(yy).nunique() < 2: raise ValueError("not usable")
            return prep(df.to_numpy(float), pd.factorize(yy)[0])
        yield nm, "real-tab", get


def franti_sets():
    for nm in ["spiral", "jain", "pathbased"]:
        def get(nm=nm):
            os.makedirs("data", exist_ok=True); p = f"data/{nm}.txt"
            if not os.path.exists(p): urllib.request.urlretrieve(FRANTI.format(nm), p)
            a = np.loadtxt(p)
            return a[:, :2], a[:, -1].astype(int)
        yield nm.capitalize(), "real-2D", get


def all_sets():
    for nm in ["Aggregation", "Compound", "D31", "Flame", "R15"]:
        yield nm, "real-2D", (lambda nm=nm: load_benchmark(nm))
    yield from franti_sets()
    yield from tabular_sets()


def load_done():
    return pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame()


def collect():
    rows = load_done().to_dict("records"); have = {r["dataset"] for r in rows}
    for nm, grp, getter in all_sets():
        if nm in have: continue
        try:
            X, y = getter()
        except Exception as e:
            print(f"  skipped {nm} ({type(e).__name__})"); continue
        try:
            r = run_dataset(nm, grp, X, y); r["d"] = X.shape[1]
        except Exception as e:
            print(f"  FAILED {nm}: {type(e).__name__}: {e}"); continue
        rows.append(r); pd.DataFrame(rows).to_csv(OUT, index=False)
        print(f"  done {nm:<14} n={len(X):<5} d={X.shape[1]:<3}", flush=True)


def report():
    df = load_done()
    if df.empty: print("no results"); return df
    df["group2"] = np.where(df.group == "real-2D", "real-2D", "real-tabular")
    # AMD Stage 1 failure counts as ARI 0 (not silently dropped)
    amd_cols = [c for c in df.columns if c.startswith(("AMD", "ABL")) and c.endswith("|ARI")]
    fail = df.get("stage1_failed", pd.Series(0, index=df.index)).fillna(0) == 1
    for c in amd_cols: df.loc[fail, c] = df.loc[fail, c].fillna(0.0)
    methods = [c[:-4] for c in df.columns if c.endswith("|ARI")]
    ours = "AMD-Ours (final)"; pd.set_option("display.width", 220)
    print("\nStage 1 failures counted as ARI 0:", int(fail.sum()), "of", len(df))
    print("\n===== per dataset: ARI =====")
    show = ["DBSCAN (k=4 knee)", "DBSCAN grid (oracle)", "HDBSCAN default", "OPTICS grid (oracle)", "AMD paper-auto (hist, no guard)", ours]
    t = df.set_index("dataset")[[m + "|ARI" for m in show]].round(3); t.columns = [m.replace("|ARI", "") for m in t.columns]
    print(t.to_string())
    for g, d in [("ALL REAL", df), ("real-2D", df[df.group2 == "real-2D"]), ("real-tabular", df[df.group2 == "real-tabular"])]:
        if d.empty: continue
        print(f"\n===== {g} ({len(d)} datasets): mean ARI / NMI =====")
        print(pd.DataFrame({"ARI": [d[f"{m}|ARI"].mean() for m in methods], "NMI": [d[f"{m}|NMI"].mean() for m in methods]},
                           index=methods).round(3).to_string())
        print(f"  paired, {ours} vs:")
        for m in methods:
            if m == ours: continue
            w, ti, l, p = paired(d[f"{ours}|ARI"].to_numpy(), d[f"{m}|ARI"].to_numpy())
            print(f"    {m:<34} wins={w:<2} ties={ti:<2} losses={l:<2} Wilcoxon p={p:.4f}")
    df.to_csv("analysis1_results_clean.csv", index=False)
    return df


def figure(df):
    show = ["DBSCAN (k=4 knee)", "DBSCAN grid (oracle)", "HDBSCAN default", "OPTICS grid (oracle)",
            "AMD paper-auto (hist, no guard)", "AMD-Ours (final)"]
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    for a, (g, d) in zip(ax, [("real-2D", df[df.group2 == "real-2D"]), ("real-tabular", df[df.group2 == "real-tabular"])]):
        if d.empty: a.axis("off"); continue
        v = [d[f"{m}|ARI"].mean() for m in show]
        a.bar(range(len(show)), v, color=["#999"] * 4 + ["#6baed6", "#d62728"])
        a.set_xticks(range(len(show))); a.set_xticklabels([m.replace(" (", "\n(") for m in show], rotation=60, ha="right", fontsize=8)
        a.set_title(f"mean ARI - {g} ({len(d)} datasets)")
        for i, x in enumerate(v): a.text(i, x + .01, f"{x:.2f}", ha="center", fontsize=8)
    plt.tight_layout(); plt.savefig("analysis1_summary.png", dpi=130)


if __name__ == "__main__":
    collect(); df = report(); figure(df)
    print("\nSaved: analysis1_results.csv, analysis1_results_clean.csv, analysis1_summary.png")
