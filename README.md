# Toward Parameter-Free Multi-Density Clustering
### Automatic Density-Level Selection and Extensions of AMD-DBSCAN

## Overview

DBSCAN is a popular density-based clustering algorithm, but it struggles with datasets containing clusters of different densities because it uses a single Eps value for the entire dataset.

AMD-DBSCAN addresses this problem by identifying multiple density levels and applying DBSCAN in layers. However, its original approach requires manual selection of the number of density levels and can sometimes select an unsuitable neighbourhood parameter.

This project re-implements and extends AMD-DBSCAN to make the clustering process more automatic and support different types of datasets.

## Research Objectives

The main objectives of this project are:

- Study and re-implement the original AMD-DBSCAN algorithm.
- Automate the selection of density levels.
- Address degenerate k-selection in the original algorithm.
- Extend the method to high-dimensional numerical data.
- Explore clustering on mixed numerical and categorical data.
- Evaluate the proposed improvements against existing clustering algorithms.

## Proposed Improvements

### 1. Automatic Density-Level Selection

The original AMD-DBSCAN requires a user to manually count peaks in the k-distance histogram to determine the number of density levels (N).

Our approach replaces this manual process with:

- Logarithmic transformation of k-distance values.
- K-means clustering with candidate values from 2 to 8.
- Silhouette Score evaluation to select the best number of groups.
- A threshold of 0.5 to determine whether multiple density levels should be used.

If the best silhouette score is below 0.5, the method uses a single density level.

### 2. Degenerate k-Selection Guard

The original adaptive parameter selection can sometimes return a k value close to the total number of data points, causing different clusters to merge.

We introduce a safeguard:

`if k > 0.5 * n:`

`    k = max(5, floor(0.1 * n))`

Where:
- `k` is the selected neighbourhood parameter.
- `n` is the total number of data points.

This prevents excessively large k values from affecting the clustering process.

### 3. High-Dimensional Data Support

We investigate dimensionality reduction techniques to improve clustering on datasets with many features.

- **PCA (Principal Component Analysis):** Reduces dimensions while preserving important variance.
- **UMAP (Uniform Manifold Approximation and Projection):** Preserves neighbourhood relationships and can capture nonlinear structures.

### 4. Mixed-Type Data Support

To handle datasets containing both numerical and categorical attributes, we explore:

- **Gower Distance:** Calculates dissimilarity between mixed numerical and categorical features.
- **Balanced Gower Distance:** Assigns equal overall weight to numerical and categorical feature groups.
- **One-Hot Encoding:** Converts categorical attributes into numerical binary features.

## Methodology

The proposed approach follows these main steps:

1. Prepare the input dataset and calculate distances.
2. Perform adaptive k selection.
3. Apply the degenerate-k guard.
4. Calculate k-distances for data points.
5. Apply logarithmic transformation.
6. Test different K-means configurations.
7. Select the number of density levels using Silhouette Score.
8. Generate candidate Eps values from cluster centres.
9. Perform layered DBSCAN clustering.
10. Generate final cluster assignments and noise labels.

## Experimental Setup

### Datasets

The experiments include:

- **21 real datasets:** Five original AMD-DBSCAN benchmark datasets and 16 additional public datasets.
- **30 held-out synthetic datasets:** Used to evaluate multi-density clustering performance.
- **High-dimensional synthetic datasets:** Used to investigate PCA and UMAP.
- **Mixed-type synthetic datasets:** Used to evaluate Gower distance, balanced Gower distance and one-hot encoding.

The synthetic datasets used in our experiments were generated independently.

### Algorithms Compared

- DBSCAN
- HDBSCAN
- OPTICS
- Automated histogram-based AMD-DBSCAN
- Proposed extended AMD-DBSCAN

Oracle and label-tuned configurations were also evaluated as upper-bound references, not as fair parameter-free comparisons.

### Evaluation Metrics

| Metric | Purpose |
|---|---|
| ARI | Measures agreement between predicted clusters and true labels, adjusted for chance. |
| NMI | Measures similarity between predicted and actual clustering. |
| Silhouette Score | Evaluates cluster separation and helps select density levels. |
| Wilcoxon Test | Compares paired algorithm results across datasets. |
| Holm Correction | Adjusts statistical significance for multiple comparisons. |

## Experimental Results

Mean Adjusted Rand Index (ARI):

| Algorithm | 21 Real Datasets | 30 Synthetic Datasets |
|---|---:|---:|
| DBSCAN | 0.318 | 0.898 |
| HDBSCAN | 0.399 | 0.984 |
| Automated Histogram AMD-DBSCAN | 0.287 | 0.819 |
| **Proposed Method** | **0.410** | **0.911** |

### Key Findings

- The proposed method outperformed the automated histogram-based AMD-DBSCAN variant on both real and synthetic datasets.
- The k-selection guard improved mean real-data ARI from 0.367 to 0.410.
- Automatic density-level selection achieved an ARI of 0.916 on the five original benchmark datasets.
- PCA provided more stable results than UMAP overall.
- Balanced Gower performed better than plain Gower in mixed-type synthetic experiments.
- HDBSCAN remained stronger on the well-separated synthetic benchmark.

## Limitations

- The implementation is a re-implementation of the original paper, not a verified exact reproduction.
- Only 21 real datasets were used in the main evaluation.
- Automatic density-level selection showed its clearest advantage over constant N = 2 on the Flame dataset.
- UMAP results can vary with random seeds.
- The proposed method struggles with certain non-convex structures, including Spiral.
- The full distance matrix requires quadratic memory space, limiting scalability.

## Technologies and Libraries

The project uses Python and scientific computing and machine learning libraries, including:

- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- UMAP
- SciPy

## References

**Base Research Paper:**

Wang, Z., Ye, Z., Du, Y., Mao, Y., Liu, Y., Wu, Z., and Wang, J. (2022).

*AMD-DBSCAN: An Adaptive Multi-density DBSCAN for Datasets of Extremely Variable Density.*

IEEE International Conference on Data Science and Advanced Analytics (DSAA), 2022.

## Project Paper

**Our Research Paper:**

*Toward Parameter-Free Multi-Density Clustering: Automatic Density-Level Selection and Extensions of AMD-DBSCAN.*

## Conclusion

This project explores improvements to AMD-DBSCAN by automating density-level selection, addressing degenerate k-selection and extending the method to high-dimensional and mixed-type datasets.

Experimental results show improvements over the automated histogram-based variant of the original method and competitive performance on real datasets, while also identifying limitations and opportunities for future research.

---

**Academic Research Project**  
Multi-Density Clustering | DBSCAN | Machine Learning | Data Mining
