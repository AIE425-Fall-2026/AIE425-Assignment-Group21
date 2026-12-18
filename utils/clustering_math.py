"""
AIE425 Intelligent Recommender Systems - Fall 2026/2027
Assignment 1: Neighborhood and Clustering-Based Collaborative Filtering
Group 21 Members:
  - Mahmoud Adel (223105471) - Team Leader - Track A
  - Esmail hamed (223105568) - Track B
  - Mohamed Adel (223105470) - Track C
Module: utils/clustering_math.py (Track D - From-Scratch User Features, Z-Score, K-Means, Silhouette & Elbow)

Implements all Section 3 mathematical algorithms directly in NumPy:
  - 3D behavioral feature vector X_u = [r_bar_u, log(1 + n_u), s_u] from training ratings only
  - Population Z-score standardization z = (x - mu) / sigma (Spec Section 6.3 Part 1 Task 2)
  - K-means++ seeding + Lloyd's iterative K-means with multiple restarts
  - Exact full-dataset Silhouette coefficient s(i) = (b(i) - a(i)) / max(a(i), b(i))
  - Normalized chord-distance Elbow rule
"""
import numpy as np

from utils import settings as S
from utils.sparse_matrix import SparseRatingMatrix


def build_user_feature_matrix(srm: SparseRatingMatrix) -> np.ndarray:
    """Compute X_u = [mean_rating, log(1 + n_u), rating_sd] for every user from training ratings only."""
    means = srm.user_means.astype(np.float64)
    counts = srm.user_counts.astype(np.float64)
    log_act = np.log1p(counts)
    # Sum of squared centered deviations per user (already stored in C_sq)
    ss_dev = np.asarray(srm.C_sq.sum(axis=1)).ravel()
    sds = np.sqrt(np.maximum(ss_dev / np.maximum(counts, 1.0), 0.0))
    return np.column_stack([means, log_act, sds])


def standardize_zscore(X: np.ndarray, mu: np.ndarray = None, sigma: np.ndarray = None):
    """Standardize each column independently using population mean and population SD (dividing by N)."""
    if mu is None:
        mu = X.mean(axis=0)
    if sigma is None:
        sigma = np.sqrt(np.mean((X - mu) ** 2, axis=0))
    safe_sigma = np.where(sigma > S.ZERO_TOL, sigma, 1.0)
    Z = (X - mu) / safe_sigma
    return Z, mu, sigma


def _kmeans_plusplus_init(Z: np.ndarray, K: int, rng: np.random.Generator) -> np.ndarray:
    """Select K initial centroids using Arthur & Vassilvitskii (2007) k-means++."""
    m, d = Z.shape
    centroids = np.empty((K, d), dtype=np.float64)
    first = int(rng.integers(0, m))
    centroids[0] = Z[first]
    min_d2 = np.sum((Z - centroids[0]) ** 2, axis=1)

    for c in range(1, K):
        tot = float(min_d2.sum())
        if tot <= S.ZERO_TOL:
            idx = int(rng.integers(0, m))
        else:
            probs = min_d2 / tot
            idx = int(rng.choice(m, p=probs))
        centroids[c] = Z[idx]
        d2_new = np.sum((Z - centroids[c]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2_new)
    return centroids


def fit_kmeans(
    Z: np.ndarray,
    K: int,
    seed: int = S.RANDOM_SEED,
    n_init: int = S.KMEANS_RESTARTS,
    max_iter: int = S.KMEANS_MAX_STEPS,
    tol: float = S.KMEANS_SHIFT_TOL,
) -> dict:
    """Run K-means from scratch across n_init k-means++ restarts and keep the lowest-WCSS solution."""
    rng = np.random.default_rng(seed)
    m, d = Z.shape
    z_norm2 = np.sum(Z ** 2, axis=1, keepdims=True)
    best = None

    for _ in range(int(n_init)):
        cent = _kmeans_plusplus_init(Z, K, rng)
        labels = np.zeros(m, dtype=np.int32)
        it_used = 0
        for it in range(1, int(max_iter) + 1):
            it_used = it
            c_norm2 = np.sum(cent ** 2, axis=1)[None, :]
            dist2 = np.maximum(z_norm2 + c_norm2 - 2.0 * (Z @ cent.T), 0.0)
            new_labels = np.argmin(dist2, axis=1).astype(np.int32)

            new_cent = np.empty_like(cent)
            counts = np.bincount(new_labels, minlength=K)
            min_pt_d2 = dist2[np.arange(m), new_labels]
            for c in range(K):
                if counts[c] > 0:
                    new_cent[c] = Z[new_labels == c].mean(axis=0)
                else:
                    far_idx = int(np.argmax(min_pt_d2))
                    new_cent[c] = Z[far_idx]
                    min_pt_d2[far_idx] = -1.0

            shift = float(np.sqrt(np.max(np.sum((new_cent - cent) ** 2, axis=1))))
            cent = new_cent
            labels = new_labels
            if shift <= tol:
                break

        final_d2 = np.sum((Z - cent[labels]) ** 2, axis=1)
        wcss = float(np.sum(final_d2))
        if best is None or wcss < best["wcss"]:
            best = {
                "K": int(K),
                "labels": labels.copy(),
                "centroids": cent.copy(),
                "wcss": wcss,
                "iterations": int(it_used),
                "sizes": np.bincount(labels, minlength=K).astype(np.int32),
            }
    return best


def pairwise_euclidean_matrix(Z: np.ndarray) -> np.ndarray:
    """Compute exact m x m Euclidean distance matrix in float64 (for m=6,040, ~291 MB)."""
    sq = np.sum(Z ** 2, axis=1)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (Z @ Z.T), 0.0)
    np.fill_diagonal(d2, 0.0)
    return np.sqrt(d2)


def exact_silhouette_scores(dist_mat: np.ndarray, labels: np.ndarray, K: int) -> np.ndarray:
    """Compute exact per-point silhouette coefficient s(i) = (b(i) - a(i)) / max(a(i), b(i))."""
    m = len(labels)
    sizes = np.bincount(labels, minlength=K)
    # Sum of distances from every point i to each cluster c
    cluster_sums = np.zeros((m, K), dtype=np.float64)
    for c in range(K):
        members = np.where(labels == c)[0]
        if members.size > 0:
            cluster_sums[:, c] = dist_mat[:, members].sum(axis=1)

    own_c = labels
    own_sizes = sizes[own_c]
    # a(i): mean distance to OTHER points in own cluster (distance to self is 0)
    a = np.where(own_sizes > 1, cluster_sums[np.arange(m), own_c] / np.maximum(own_sizes - 1, 1), 0.0)

    # b(i): minimum mean distance to any other non-empty cluster
    mean_to_c = np.full((m, K), np.inf, dtype=np.float64)
    for c in range(K):
        if sizes[c] > 0:
            mean_to_c[:, c] = cluster_sums[:, c] / float(sizes[c])
    mean_to_c[np.arange(m), own_c] = np.inf
    b = np.min(mean_to_c, axis=1)

    denom = np.maximum(a, b)
    s = np.where((own_sizes > 1) & (denom > S.ZERO_TOL), (b - a) / denom, 0.0)
    return s


def chord_elbow_distances(k_list, wcss_list) -> dict:
    """Compute perpendicular distance of each normalized (K, WCSS) point from the endpoints chord."""
    ks = np.asarray(k_list, dtype=np.float64)
    ws = np.asarray(wcss_list, dtype=np.float64)
    xn = (ks - ks[0]) / max(ks[-1] - ks[0], 1e-12)
    yn = (ws - ws[-1]) / max(ws[0] - ws[-1], 1e-12)
    # Chord runs from (0, 1) at ks[0] to (1, 0) at ks[-1]: line x + y - 1 = 0
    # General chord between p0=(xn[0], yn[0]) and p1=(xn[-1], yn[-1]):
    dx, dy = xn[-1] - xn[0], yn[-1] - yn[0]
    norm = float(np.hypot(dx, dy))
    dists = np.abs(dy * xn - dx * yn + xn[-1] * yn[0] - yn[-1] * xn[0]) / max(norm, 1e-12)
    best_idx = int(np.argmax(dists))
    return {
        "distances": {int(k): float(d) for k, d in zip(k_list, dists)},
        "elbow_K": int(k_list[best_idx]),
    }
