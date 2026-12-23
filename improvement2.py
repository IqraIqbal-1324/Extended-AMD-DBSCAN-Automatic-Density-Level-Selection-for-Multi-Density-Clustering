"""
IMPROVEMENT #2  -  AMD-DBSCAN for HIGH-DIMENSIONAL and MIXED-TYPE data
=========================================================================
The original paper only runs on 2-D numeric data and uses plain Euclidean distance.
This module adds two things (both plug into amd_dbscan.py, which now accepts a
precomputed distance matrix D):

 (a) HIGH-DIMENSIONAL data  ->  reduce first (PCA to 90% variance, or UMAP if installed),
     then run AMD-DBSCAN. Also gives a 'distance contrast' diagnostic showing WHY raw
     Euclidean distance breaks down in many dimensions.

 (b) MIXED numeric + categorical data -> Gower distance computed here, plus a
     TYPE-BALANCED Gower (our variant):
        * plain Gower gives every column equal weight, so if there are many categorical
          columns they dominate (a category mismatch always costs the full 1.0);
        * balanced Gower gives the numeric block and the categorical block equal total
          weight, and uses a robust 5th-95th percentile range for numeric scaling so
          that outliers do not squash all other differences.
"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from amd_dbscan import (amd_dbscan, sorted_distance_matrix, pairwise_distances,
                        DBSCAN)


# ---------------------------------------------------------------- distances
def gower_matrix(X_num, X_cat, balanced=False, robust_range=None):
    """n x n Gower distance.
    X_num : (n, p_num) float array or None      X_cat : (n, p_cat) array of category codes or None
    balanced=True  -> numeric block and categorical block each get total weight 0.5
                      (if both exist) and a robust 5-95 percentile range is used.
    """
    if robust_range is None:
        robust_range = balanced
    n = (X_num if X_num is not None else X_cat).shape[0]
    p_num = 0 if X_num is None else X_num.shape[1]
    p_cat = 0 if X_cat is None else X_cat.shape[1]
    if balanced and p_num and p_cat:
        w_num, w_cat = 0.5 / p_num, 0.5 / p_cat
    else:
        w_num = w_cat = 1.0 / (p_num + p_cat)
    D = np.zeros((n, n))
    for j in range(p_num):
        col = np.asarray(X_num[:, j], dtype=float)
        if robust_range:
            lo, hi = np.percentile(col, [5, 95])
        else:
            lo, hi = col.min(), col.max()
        rng = hi - lo if hi > lo else 1.0
        D += w_num * np.minimum(np.abs(col[:, None] - col[None, :]) / rng, 1.0)
    for j in range(p_cat):
        col = np.asarray(X_cat[:, j])
        D += w_cat * (col[:, None] != col[None, :])
    return D


def onehot_euclid(X_num, X_cat):
    """Common baseline: standardise numbers, one-hot the categories, plain Euclidean."""
    parts = []
    if X_num is not None:
        parts.append(StandardScaler().fit_transform(X_num))
    if X_cat is not None:
        for j in range(X_cat.shape[1]):
            codes = np.unique(X_cat[:, j])
            parts.append((X_cat[:, [j]] == codes[None, :]).astype(float))
    return np.hstack(parts)


# ---------------------------------------------------------------- reduction
def reduce_pca(X, var=0.90, scale=True):
    Xs = StandardScaler().fit_transform(X) if scale else X
    p = PCA(n_components=var, svd_solver="full").fit(Xs)
    return p.transform(Xs), p.n_components_


def reduce_umap(X, n_components=10, n_neighbors=15, scale=True, seed=0):
    """Needs `pip install umap-learn`. Returns None if not installed."""
    try:
        import umap
    except Exception:
        return None
    Xs = StandardScaler().fit_transform(X) if scale else X
    return umap.UMAP(n_components=n_components, n_neighbors=n_neighbors, min_dist=0.0,
                     random_state=seed).fit_transform(Xs)


def distance_contrast(X):
    """Mean over points of (farthest - nearest) / nearest. Falls toward 0 as the number of
    dimensions grows ('distance concentration'): all points look equally far apart."""
    sd = sorted_distance_matrix(X)
    return float(np.mean((sd[:, -1] - sd[:, 1]) / np.maximum(sd[:, 1], 1e-12)))


# ---------------------------------------------------------------- runners
def single_dbscan_D(D, k=4):
    """Plain DBSCAN baseline on a precomputed distance matrix (k=4, Eps at the knee)."""
    sd = np.sort(D, axis=1)
    kd = np.sort(sd[:, k])
    x = np.arange(len(kd))
    line = kd[0] + (kd[-1] - kd[0]) * x / (len(kd) - 1)
    eps = max(kd[np.argmax(line - kd)], 1e-9)
    return DBSCAN(eps=eps, min_samples=k, metric="precomputed").fit_predict(D)


def safe_amd(X=None, D=None):
    """AMD-DBSCAN (Improvement 1 + Stage-1 guard). Returns labels, or None if Stage 1
    fails to find a stable cluster count (the paper's method can do this)."""
    try:
        lab, _ = amd_dbscan(X, auto=True, verbose=False, D=D, guard=True)
        return lab
    except RuntimeError:
        return None
