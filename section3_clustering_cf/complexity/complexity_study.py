"""
AIE425 Intelligent Recommender Systems - Fall 2026/2027
Assignment 1: Neighborhood and Clustering-Based Collaborative Filtering
Group 21 Members:
  - Mahmoud Adel (223105471) - Team Leader - Track A (Lead: Section 3 Part 3)
  - Esmail hamed (223105568) - Track B
  - Mohamed Adel (223105470) - Track C
Module: section3_clustering_cf/complexity/complexity_study.py

Implements Section THREE Part 3: Computational Complexity Challenge (Tasks 1-10 & Q3.9-Q3.12),
comparing Global CF, Strict Clustering CF, and Boundary-Relaxed Clustering CF across all
K in {5, 10, 15, 20, 30, 50} on theoretical pair counts, stage-separated measured runtimes
(offline all-pairs CPU time + online similarity vs prediction wall-clock time), dense 64-bit
memory estimates, cluster imbalance, and offline vs online break-even analysis.
Outputs: results/section3/complexity/* and results/final/R8_computational_efficiency.csv
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kmeans"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "neighbor_preservation"))
from utils import settings as S
from utils.sparse_matrix import build_split_matrix, read_target_users
from utils.cf_math import prepare_candidate_views, compute_user_similarities, apply_discount, score_predictions
from utils.clustering_math import build_user_feature_matrix, standardize_zscore, fit_kmeans
from kmeans_cf_experiment import get_mc_baseline_hyperparams, benchmark_ub_online
from missing_neighbor_study import benchmark_relaxed_online

OUT_DIR = S.SEC3_FOLDER / "complexity"
KM_DIR = S.SEC3_FOLDER / "kmeans"
NP_DIR = S.SEC3_FOLDER / "neighbor_preservation"


def _unordered_pairs_count(sizes) -> int:
    sz = np.asarray(sizes, dtype=np.int64)
    return int(np.sum(sz * (sz - 1) // 2))


def _policy_relaxed_cross_blocks(Z: np.ndarray, labels: np.ndarray, centroids: np.ndarray, L_probe: int):
    """Compute exact unordered cross-cluster user pairs and disjoint computation blocks under L_probe relaxation.

    An unordered pair {u, v} with c(u) = a != b = c(v) is probed by the policy iff b in TopL(Z_u) or a in TopL(Z_v).
    By inclusion-exclusion over C_a x C_b, exact unordered cross-pair count is:
      |U_{a->b}| * |C_b| + |U_{b->a}| * (|C_a| - |U_{a->b}|).
    """
    K = int(centroids.shape[0])
    members = [np.where(labels == c)[0] for c in range(K)]
    # Precompute each user's L_probe nearest external clusters
    d2_all = ((Z[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    d2_all[np.arange(len(labels)), labels] = np.inf
    top_l = np.argsort(d2_all, axis=1)[:, : int(L_probe)]

    exact_cross_pairs = 0
    block_closure_pairs = 0
    cross_blocks = []
    for a in range(K):
        ma = members[a]
        if len(ma) == 0:
            continue
        top_a = top_l[ma]
        for b in range(a + 1, K):
            mb = members[b]
            if len(mb) == 0:
                continue
            top_b = top_l[mb]
            a_to_b_mask = (top_a == b).any(axis=1)
            b_to_a_mask = (top_b == a).any(axis=1)
            u_ab = ma[a_to_b_mask]
            u_ba = mb[b_to_a_mask]
            if len(u_ab) == 0 and len(u_ba) == 0:
                continue
            block_closure_pairs += int(len(ma) * len(mb))
            rem_a = ma[~a_to_b_mask]
            exact_cross_pairs += int(len(u_ab) * len(mb) + len(u_ba) * len(rem_a))
            if len(u_ab) > 0:
                cross_blocks.append((u_ab, mb, False))
            if len(u_ba) > 0 and len(rem_a) > 0:
                cross_blocks.append((u_ba, rem_a, False))
    return exact_cross_pairs, block_closure_pairs, cross_blocks


def _time_offline_blocks(srm, blocks, beta_val, block_size: int = 300, repeats: int = 3) -> dict:
    """Measure median CPU and wall-clock time to compute discounted MC similarities over unordered user blocks."""
    cpu_runs, wall_runs = [], []
    entries = 0
    for rep in range(repeats):
        ent_rep = 0
        with S.StageWatch() as sw:
            for rows_a, rows_b, upper_only in blocks:
                if len(rows_a) == 0 or len(rows_b) == 0:
                    continue
                if upper_only:
                    views = prepare_candidate_views(srm, rows_a, measures=("MC",))
                    for start in range(0, len(rows_a), block_size):
                        sub_a = rows_a[start : start + block_size]
                        sub_b = rows_a[start:]
                        v_sub = prepare_candidate_views(srm, sub_b, measures=("MC",)) if start > 0 else views
                        sm = compute_user_similarities(srm, sub_a, cand_views=v_sub, measures=("MC",))
                        _ = apply_discount(sm["MC"], sm["n"], beta_val)
                        ent_rep += int(len(sub_a) * len(sub_b))
                else:
                    views_b = prepare_candidate_views(srm, rows_b, measures=("MC",))
                    for start in range(0, len(rows_a), block_size):
                        sub_a = rows_a[start : start + block_size]
                        sm = compute_user_similarities(srm, sub_a, cand_views=views_b, measures=("MC",))
                        _ = apply_discount(sm["MC"], sm["n"], beta_val)
                        ent_rep += int(len(sub_a) * len(rows_b))
        cpu_runs.append(max(sw.cpu, 1e-6))
        wall_runs.append(max(sw.wall, 1e-6))
        if rep == 0:
            entries = ent_rep
    return {
        "cpu_seconds": float(np.median(cpu_runs)),
        "wall_seconds": float(np.median(wall_runs)),
        "entries_computed": entries,
    }


def main():
    S.section_header("SECTION 3 - PART 3: Computational Complexity Analysis")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    mc_cfg = get_mc_baseline_hyperparams()
    K_sel = int(S.read_json(KM_DIR / "selected_K.json")["selected_K"])
    rel_cfg = S.read_json(NP_DIR / "selected_relaxation.json")
    L_sel, R_sel = int(rel_cfg["L"]), int(rel_cfg["R"])

    srm = build_split_matrix("train")
    pairs_te = pd.read_csv(S.SPLITS_FOLDER / "target_test_pairs.csv")
    targets = read_target_users()
    t_rows = np.array([srm.u_to_row[int(u)] for u in targets["user_id"]], dtype=np.int32)

    m = srm.m
    n = srm.n
    C_global = m * (m - 1) // 2

    labels_df = pd.read_csv(KM_DIR / "cluster_labels_train.csv").set_index("user_id").loc[srm.user_ids]
    cf_te_df = pd.read_csv(KM_DIR / "cluster_cf_vs_global_test.csv")
    km_te_df = pd.read_csv(KM_DIR / "kmeans_results.csv")
    km_te_df = km_te_df[km_te_df["stage"] == "test"].set_index("K")
    Z_tr, _, _ = standardize_zscore(build_user_feature_matrix(srm))

    # Global offline & stage-separated online timings
    all_idx = np.arange(m, dtype=np.int32)
    off_glob = _time_offline_blocks(srm, [(all_idx, all_idx, True)], mc_cfg["beta"])
    _, c_glob_on, sim_glob_on, pred_glob_on, tot_glob_on = benchmark_ub_online(srm, pairs_te, t_rows, None, mc_cfg)

    mem_global_mb = (8.0 * m * m) / 1e6
    mem_global_gb = (8.0 * m * m) / 1e9

    rows = []
    for K in S.CLUSTER_K_GRID:
        lab = labels_df[f"K{K}"].to_numpy(dtype=np.int32)
        cent = np.load(KM_DIR / f"centroids_test_K{K}.npy")
        sizes = np.bincount(lab, minlength=K).astype(np.int64)
        C_clus = _unordered_pairs_count(sizes)

        q_b, r_b = divmod(m, K)
        bal_sizes = np.array([q_b + 1] * r_b + [q_b] * (K - r_b), dtype=np.int64)
        C_bal = _unordered_pairs_count(bal_sizes)

        L_eff = min(L_sel, K - 1)
        cross_pairs, block_closure_cross, cross_blocks = _policy_relaxed_cross_blocks(Z_tr, lab, cent, L_eff)
        C_rel = C_clus + cross_pairs
        C_rel_closure = C_clus + block_closure_cross

        members = [np.where(lab == c)[0] for c in range(K)]
        own_blocks = [(idx_c, idx_c, True) for idx_c in members]
        off_cl = _time_offline_blocks(srm, own_blocks, mc_cfg["beta"])
        off_rl = _time_offline_blocks(srm, own_blocks + cross_blocks, mc_cfg["beta"])

        _, c_on_cl, sim_on_cl, pred_on_cl, tot_on_cl = benchmark_ub_online(srm, pairs_te, t_rows, lab, mc_cfg)
        relaxed_preds, _, _, c_on_rl, sim_on_rl, pred_on_rl, tot_on_rl = benchmark_relaxed_online(
            srm, pairs_te, t_rows, lab, cent, Z_tr, mc_cfg, L_eff, R_sel
        )

        relaxed_score = score_predictions(relaxed_preds)
        cf_row = cf_te_df[cf_te_df["K"] == K].iloc[0]
        sum_sq_sz = float(np.sum(sizes.astype(np.float64) ** 2))
        mem_cl_mb = 8.0 * sum_sq_sz / 1e6
        mem_rl_mb = 8.0 * (sum_sq_sz + 2.0 * cross_pairs) / 1e6
        km_fit_s = float(km_te_df.loc[K, "fit_seconds_10_restarts"])

        rows.append({
            "K": int(K),
            "C_global": int(C_global),
            "C_cluster": int(C_clus),
            "reduction_pct": float(100.0 * (1.0 - C_clus / C_global)),
            "reduction_factor": float(C_global / C_clus),
            "C_balanced_ideal": int(C_bal),
            "imbalance_inflation_ratio": float(C_clus / C_bal),
            "largest_cluster_share_pct": float(100.0 * _unordered_pairs_count([sizes.max()]) / max(C_clus, 1)),
            "C_relaxed": int(C_rel),
            "C_relaxed_block_closure": int(C_rel_closure),
            "relaxed_reduction_pct": float(100.0 * (1.0 - C_rel / C_global)),
            "offline_cpu_s_global": off_glob["cpu_seconds"],
            "offline_cpu_s_strict": off_cl["cpu_seconds"],
            "offline_cpu_s_relaxed": off_rl["cpu_seconds"],
            "offline_wall_s_global": off_glob["wall_seconds"],
            "offline_wall_s_strict": off_cl["wall_seconds"],
            "offline_wall_s_relaxed": off_rl["wall_seconds"],
            "offline_total_incl_kmeans_s_strict": float(off_cl["wall_seconds"] + km_fit_s),
            "offline_total_incl_kmeans_s_relaxed": float(off_rl["wall_seconds"] + km_fit_s),
            "measured_offline_speedup_strict": float(off_glob["cpu_seconds"] / off_cl["cpu_seconds"]),
            "measured_offline_speedup_strict_incl_kmeans": float(off_glob["wall_seconds"] / (off_cl["wall_seconds"] + km_fit_s)),
            "measured_offline_speedup_relaxed": float(off_glob["cpu_seconds"] / off_rl["cpu_seconds"]),
            "online_comparisons_global": int(c_glob_on),
            "online_comparisons_strict": int(c_on_cl),
            "online_comparisons_relaxed": int(c_on_rl),
            "online_sim_s_global": sim_glob_on,
            "online_pred_s_global": pred_glob_on,
            "online_total_s_global": tot_glob_on,
            "online_sim_s_strict": sim_on_cl,
            "online_pred_s_strict": pred_on_cl,
            "online_total_s_strict": tot_on_cl,
            "online_sim_s_relaxed": sim_on_rl,
            "online_pred_s_relaxed": pred_on_rl,
            "online_total_s_relaxed": tot_on_rl,
            "measured_online_speedup_strict": float(tot_glob_on / tot_on_cl),
            "measured_online_speedup_relaxed": float(tot_glob_on / tot_on_rl),
            "memory_MB_global_dense": mem_global_mb,
            "memory_MB_strict_dense": mem_cl_mb,
            "memory_MB_relaxed_dense": mem_rl_mb,
            "memory_GB_global_dense": mem_global_gb,
            "memory_GB_strict_dense": mem_cl_mb / 1e3,
            "memory_GB_relaxed_dense": mem_rl_mb / 1e3,
            "kmeans_fit_seconds": km_fit_s,
            "silhouette_seconds": float(km_te_df.loc[K, "silhouette_seconds"]),
            "MAE_strict": float(cf_row["MAE"]),
            "RMSE_strict": float(cf_row["RMSE"]),
            "coverage_strict_pct": float(cf_row["coverage_pct"]),
            "MAE_relaxed": relaxed_score["MAE"],
            "RMSE_relaxed": relaxed_score["RMSE"],
            "coverage_relaxed_pct": relaxed_score["coverage_pct"],
            "n_predicted_relaxed": relaxed_score["n_predicted"],
        })

    comp_df = pd.DataFrame(rows)
    S.write_csv(comp_df, OUT_DIR / "complexity_by_K.csv")
    S.write_csv(comp_df, S.FINAL_FOLDER / "R8_computational_efficiency.csv")

    # Fig 22: 3-panel complexity trade-off across K
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1))
    axes[0].plot(comp_df["K"], comp_df["reduction_factor"], "o-", color="#2b6cb0", label="Theoretical C_global / C_cluster")
    axes[0].plot(comp_df["K"], comp_df["measured_offline_speedup_strict"], "s-", color="#dd6b20", label="Measured offline speed-up")
    axes[0].plot(comp_df["K"], comp_df["measured_online_speedup_strict"], "^-", color="#2f855a", label="Measured online speed-up")
    axes[0].set_xticks(S.CLUSTER_K_GRID)
    axes[0].set(title="Theoretical Reduction vs. Measured Speed-Up", xlabel="K", ylabel="Speed-Up Factor (x)")
    axes[0].legend(fontsize=7.6)

    x_b = np.arange(len(comp_df))
    bw = 0.36
    axes[1].bar(x_b - bw / 2, comp_df["memory_MB_strict_dense"], width=bw, color="#3182ce", label="Strict cluster dense")
    axes[1].bar(x_b + bw / 2, comp_df["memory_MB_relaxed_dense"], width=bw, color="#38a169", label=f"Boundary-relaxed (L={L_sel}) dense")
    axes[1].axhline(mem_global_mb, color="#c53030", ls="--", label=f"Global dense ({mem_global_mb:.1f} MB / {mem_global_gb:.3f} GB)")
    axes[1].set_xticks(x_b, comp_df["K"].astype(str))
    axes[1].set(title="Dense 64-Bit Similarity Storage", xlabel="K", ylabel="Memory (MB)")
    axes[1].legend(fontsize=7.3)

    ax2 = axes[2].twinx()
    axes[2].plot(comp_df["K"], comp_df["MAE_strict"], "o-", color="#2b6cb0", label="Test MAE (left)")
    ax2.plot(comp_df["K"], comp_df["coverage_strict_pct"], "s--", color="#2f855a", label="Coverage % (right)")
    axes[2].plot(comp_df["K"], comp_df["MAE_relaxed"], "o:", color="#805ad5", label="Relaxed MAE (left)")
    ax2.plot(comp_df["K"], comp_df["coverage_relaxed_pct"], "s:", color="#dd6b20", label="Relaxed coverage (right)")
    axes[2].set_xticks(S.CLUSTER_K_GRID)
    axes[2].set(title="Strict & Relaxed Accuracy/Coverage vs. K", xlabel="K", ylabel="Test MAE")
    ax2.set_ylabel("Coverage (%)")
    h1, l1 = axes[2].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    axes[2].legend(h1 + h2, l1 + l2, fontsize=7.6, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
    S.export_plot(fig, OUT_DIR / "fig22_complexity_vs_K.png")

    # Q3.11: Different partitions with the exact same K = K_sel
    q311_rows = []
    for sd in (1, 17, 99, 425, 2026):
        sol_1 = fit_kmeans(Z_tr, K_sel, seed=sd, n_init=1)
        sz_1 = sol_1["sizes"].astype(np.int64)
        q311_rows.append({
            "partition_config": f"Single K-means run (seed={sd}, n_init=1)",
            "K": K_sel,
            "WCSS": float(sol_1["wcss"]),
            "C_cluster": _unordered_pairs_count(sz_1),
            "max_cluster_size": int(sz_1.max()),
            "min_cluster_size": int(sz_1.min()),
        })
    # Skewed quantile partition vs exact integer balanced partition
    skew_edges = np.quantile(srm.user_counts, np.linspace(0, 1, K_sel + 1) ** 2.2)
    skew_lab = np.clip(np.searchsorted(skew_edges, srm.user_counts, side="right") - 1, 0, K_sel - 1)
    sz_sk = np.bincount(skew_lab, minlength=K_sel).astype(np.int64)
    q311_rows.append({
        "partition_config": "Skewed activity-quantile bins",
        "K": K_sel,
        "WCSS": np.nan,
        "C_cluster": _unordered_pairs_count(sz_sk),
        "max_cluster_size": int(sz_sk.max()),
        "min_cluster_size": int(sz_sk.min()),
    })
    q_s, r_s = divmod(m, K_sel)
    sz_bal_s = np.array([q_s + 1] * r_s + [q_s] * (K_sel - r_s), dtype=np.int64)
    q311_rows.append({
        "partition_config": "Exact integer balanced partition",
        "K": K_sel,
        "WCSS": np.nan,
        "C_cluster": _unordered_pairs_count(sz_bal_s),
        "max_cluster_size": int(sz_bal_s.max()),
        "min_cluster_size": int(sz_bal_s.min()),
    })
    S.write_csv(pd.DataFrame(q311_rows), OUT_DIR / "q311_same_K_partitions.csv")

    # Task 10 & Lecture L08/L09 asymptotic offline/online complexity bounds
    sel_row = comp_df[comp_df["K"] == K_sel].iloc[0]
    with S.StageWatch() as sw_feat:
        _ = standardize_zscore(build_user_feature_matrix(srm))
    fit_k_sec = float(sel_row["kmeans_fit_seconds"])
    saved_per_req = (tot_glob_on - float(sel_row["online_total_s_strict"])) / len(t_rows)
    breakeven_reqs = float((sw_feat.wall + fit_k_sec) / saved_per_req) if saved_per_req > 0 else None

    # Max co-rated items between any two users (n') and max common raters between any two movies (m')
    u_ov_mat = (srm.M @ srm.M.T).toarray()
    np.fill_diagonal(u_ov_mat, 0)
    n_prime = int(u_ov_mat.max())
    i_ov_mat = (srm.M_csc.T @ srm.M_csc).toarray()
    np.fill_diagonal(i_ov_mat, 0)
    m_prime = int(i_ov_mat.max())

    S.write_json({
        "m_users": m,
        "n_items": n,
        "selected_K": K_sel,
        "C_global": int(C_global),
        "selected_K_metrics": sel_row.to_dict(),
        "offline_vs_online": {
            "feature_and_zscore_seconds": sw_feat.wall,
            "kmeans_fit_seconds_K_selected": fit_k_sec,
            "silhouette_all_K_seconds": float(comp_df["silhouette_seconds"].sum()),
            "saved_online_seconds_per_user_request": float(saved_per_req),
            "break_even_user_requests": breakeven_reqs,
        },
        "lecture_asymptotic_bounds": {
            "n_prime_max_corated_movies": n_prime,
            "m_prime_max_common_raters": m_prime,
            "ub_offline_ops_m2_nprime": float((m ** 2) * n_prime),
            "ib_offline_ops_n2_mprime": float((n ** 2) * m_prime),
            "ub_dense_MB": mem_global_mb,
            "ib_dense_MB": float(8.0 * n * n / 1e6),
            "space_ratio_ub_over_ib": float((m * m) / (n * n)),
        },
    }, OUT_DIR / "part3_s3_summary.json")
    print(f"C_global = {C_global:,} | At K={K_sel}: C_cluster = {int(sel_row['C_cluster']):,} "
          f"({sel_row['reduction_pct']:.1f}% reduction, offline {sel_row['measured_offline_speedup_strict']:.2f}x, "
          f"online {sel_row['measured_online_speedup_strict']:.2f}x)")


if __name__ == "__main__":
    main()
