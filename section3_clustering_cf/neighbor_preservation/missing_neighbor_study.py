"""
AIE425 Intelligent Recommender Systems - Fall 2026/2027
Assignment 1: Neighborhood and Clustering-Based Collaborative Filtering
Group 21 Members:
  - Mahmoud Adel (223105471) - Team Leader - Track A
  - Esmail hamed (223105568) - Track B (Lead: Section 3 Part 2)
  - Mohamed Adel (223105470) - Track C
Module: section3_clustering_cf/neighbor_preservation/missing_neighbor_study.py

Implements Section THREE Part 2: The Missing Neighbor Problem (Tasks 1-9 & Q3.5-Q3.8),
computing NP@10(u), inspecting the 5 lowest-NP target users, tuning a centroid-distance
boundary-relaxation strategy on validation, and comparing strict vs relaxed clustering on test.
Outputs: results/section3/neighbor_preservation/* and results/final/R7_neighbor_preservation.csv
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kmeans"))
from utils import settings as S
from utils.sparse_matrix import build_split_matrix, read_target_users
from utils.cf_math import (
    prepare_candidate_views,
    compute_user_similarities,
    apply_discount,
    select_topk_neighbors,
    predict_ub_pairs,
    score_predictions,
    score_common_subset,
    pick_validation_winner,
)
from utils.clustering_math import build_user_feature_matrix, standardize_zscore
from kmeans_cf_experiment import get_mc_baseline_hyperparams, benchmark_ub_online

OUT_DIR = S.SEC3_FOLDER / "neighbor_preservation"
KM_DIR = S.SEC3_FOLDER / "kmeans"


def benchmark_relaxed_online(
    srm,
    pairs_df: pd.DataFrame,
    t_rows: np.ndarray,
    labels: np.ndarray,
    centroids: np.ndarray,
    Z_mat: np.ndarray,
    mc_cfg: dict,
    L_probe: int,
    R_cap: int,
    repeats: int = S.BENCHMARK_REPEATS,
):
    """Benchmark boundary-relaxed user-based CF across 30 target requests with separate sim & pred timers.

    Policy: search all members of the target's own cluster PLUS members of the L_probe closest external
    centroids in standardized 3D feature space; allow at most R_cap external candidates into the top-k pool.
    """
    sim_times, pred_times = [], []
    last_preds = None
    own_comps = 0
    cross_comps = 0
    pairs_by_u = {int(uid): grp for uid, grp in pairs_df.groupby("user_id")}
    n_cl = int(centroids.shape[0])
    cluster_members = {c: np.where(labels == c)[0] for c in range(n_cl)}
    cluster_views = {c: prepare_candidate_views(srm, cluster_members[c], measures=("MC",)) for c in range(n_cl)}
    full_ds_buf = np.full((1, srm.m), np.nan, dtype=np.float64)
    full_ov_buf = np.zeros((1, srm.m), dtype=np.float64)

    for rep in range(repeats):
        t_sim = 0.0
        t_pred = 0.0
        chunks = []
        own_c_acc = 0
        cross_c_acc = 0

        for u_row in t_rows:
            uid = int(srm.user_ids[u_row])
            u_pairs = pairs_by_u.get(uid)
            c_own = int(labels[u_row])

            with S.StageWatch() as sw_s:
                d_cent = np.sum((centroids - Z_mat[u_row]) ** 2, axis=1)
                d_cent[c_own] = np.inf
                near_clusters = [int(c) for c in np.argsort(d_cent)[: int(L_probe)]]

                probed_clusters = [c_own] + near_clusters
                own_idx = cluster_members[c_own]
                cand_idx = np.concatenate([cluster_members[c] for c in probed_clusters])
                own_c_acc += max(int(len(own_idx)) - 1, 0)
                cross_c_acc += int(len(cand_idx) - len(own_idx))

                mc_parts, ov_parts = [], []
                for c_id in probed_clusters:
                    sm_c = compute_user_similarities(srm, [u_row], cand_views=cluster_views[c_id], measures=("MC",))
                    mc_parts.append(sm_c["MC"][0])
                    ov_parts.append(sm_c["n"][0])
                mc_1d = np.concatenate(mc_parts)
                ov_1d = np.concatenate(ov_parts)
                ds_1d = apply_discount(mc_1d, ov_1d, mc_cfg["beta"])

                # Enforce cap of at most R_cap external neighbors before top-k truncation
                ranked_local = select_topk_neighbors(ds_1d, ov_1d, len(cand_idx), entity_ids=srm.user_ids[cand_idx])
                kept_global = []
                ext_used = 0
                for loc_i in ranked_local:
                    g_row = int(cand_idx[loc_i])
                    if labels[g_row] == c_own:
                        kept_global.append(g_row)
                    elif ext_used < int(R_cap):
                        kept_global.append(g_row)
                        ext_used += 1
                    if len(kept_global) >= mc_cfg["k"]:
                        break

                full_ds_buf[0, cand_idx] = ds_1d
                full_ov_buf[0, cand_idx] = ov_1d
                nl = {int(u_row): np.asarray(kept_global, dtype=np.int32)}
            t_sim += sw_s.wall

            if u_pairs is not None and len(u_pairs) > 0:
                with S.StageWatch() as sw_p:
                    pr_u = predict_ub_pairs(srm, u_pairs, {int(u_row): 0}, full_ds_buf, full_ov_buf, "MC", mc_cfg["k"], neighbor_lists=nl)
                t_pred += sw_p.wall
                if rep == 0:
                    chunks.append(pr_u)

            full_ds_buf[0, cand_idx] = np.nan
            full_ov_buf[0, cand_idx] = 0.0

        sim_times.append(t_sim)
        pred_times.append(t_pred)
        if rep == 0:
            own_comps = own_c_acc
            cross_comps = cross_c_acc
            last_preds = pd.concat(chunks, ignore_index=True).sort_values(["user_id", "item_id"], kind="stable").reset_index(drop=True)

    med_sim = float(np.median(sim_times))
    med_pred = float(np.median(pred_times))
    return last_preds, own_comps, cross_comps, own_comps + cross_comps, med_sim, med_pred, med_sim + med_pred


def main():
    S.section_header("SECTION 3 - PART 2: The Missing Neighbor Problem & Boundary Relaxation")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    mc_cfg = get_mc_baseline_hyperparams()
    K_sel = int(S.read_json(KM_DIR / "selected_K.json")["selected_K"])
    targets = read_target_users()
    t_uids = targets["user_id"].to_numpy(dtype=np.int32)

    srm_tr = build_split_matrix("train")
    pairs_te = pd.read_csv(S.SPLITS_FOLDER / "target_test_pairs.csv")
    labels_tr_df = pd.read_csv(KM_DIR / "cluster_labels_train.csv").set_index("user_id").loc[srm_tr.user_ids]
    lab_sel = labels_tr_df[f"K{K_sel}"].to_numpy(dtype=np.int32)

    t_rows = np.array([srm_tr.u_to_row[int(u)] for u in t_uids], dtype=np.int32)
    sims_g = compute_user_similarities(srm_tr, t_rows, measures=("MC",))
    ds_g = apply_discount(sims_g["MC"], sims_g["n"], mc_cfg["beta"])
    ov_g = sims_g["n"]

    # Tasks 1-4: Global top-10 neighbors, cluster memberships, per-user and average NP@10
    nbr_membership_rows = []
    np_user_rows = []
    n_excluded_empty_global = 0

    pr_glob = pd.read_csv(KM_DIR / "predictions_test_global_MC.csv")
    pr_cl = pd.read_csv(KM_DIR / f"predictions_test_cluster_K{K_sel}.csv")
    both_gc = pr_glob.merge(pr_cl, on=["user_id", "item_id", "rating"], suffixes=("_glob", "_clus"))

    for pos, (uid, u_row) in enumerate(zip(t_uids, t_rows)):
        c_u = int(lab_sel[u_row])
        g_top10 = select_topk_neighbors(ds_g[pos], ov_g[pos], 10)
        # Cluster-restricted top-10 for L09 NP(u) comparison
        in_c_mask = lab_sel == c_u
        ds_c_row = np.where(in_c_mask, ds_g[pos], np.nan)
        c_top10 = set(select_topk_neighbors(ds_c_row, ov_g[pos], 10).tolist())

        preserved_cnt = 0
        for rnk, v_row in enumerate(g_top10, 1):
            c_v = int(lab_sel[v_row])
            same_c = int(c_v == c_u)
            preserved_cnt += same_c
            nbr_membership_rows.append({
                "target_user": int(uid),
                "target_cluster": c_u,
                "rank_global": rnk,
                "neighbor_user": int(srm_tr.user_ids[v_row]),
                "neighbor_cluster": c_v,
                "preserved_in_cluster": bool(same_c),
                "discounted_MC": float(ds_g[pos, v_row]),
                "n_corated": int(ov_g[pos, v_row]),
            })

        if len(g_top10) == 0:
            n_excluded_empty_global += 1
            np10_val = np.nan
            l09_np_pct = np.nan
        else:
            np10_val = preserved_cnt / float(len(g_top10))
            l09_np_pct = 100.0 * len(set(g_top10.tolist()) & c_top10) / len(g_top10)

        u_sub = both_gc[both_gc["user_id"] == int(uid)]
        u_com = u_sub.dropna(subset=["pred_glob", "pred_clus"])
        mae_g_own = float((u_sub.dropna(subset=["pred_glob"])["rating"] - u_sub.dropna(subset=["pred_glob"])["pred_glob"]).abs().mean())
        mae_c_own = float((u_sub.dropna(subset=["pred_clus"])["rating"] - u_sub.dropna(subset=["pred_clus"])["pred_clus"]).abs().mean())
        mae_g_com = float((u_com["rating"] - u_com["pred_glob"]).abs().mean()) if len(u_com) else np.nan
        mae_c_com = float((u_com["rating"] - u_com["pred_clus"]).abs().mean()) if len(u_com) else np.nan

        np_user_rows.append({
            "target_user": int(uid),
            "activity_group": str(targets.loc[targets["user_id"] == uid, "activity_group"].iloc[0]),
            "target_cluster": c_u,
            "cluster_size": int((lab_sel == c_u).sum()),
            "preserved_count": preserved_cnt,
            "NP_at_10": np10_val,
            "L09_NP_pct": l09_np_pct,
            "n_test_pairs": int(len(u_sub)),
            "cov_global_pct": float(100.0 * u_sub["pred_glob"].notna().mean()),
            "cov_cluster_pct": float(100.0 * u_sub["pred_clus"].notna().mean()),
            "n_common_pairs": int(len(u_com)),
            "MAE_global_own": mae_g_own,
            "MAE_cluster_own": mae_c_own,
            "MAE_global_common": mae_g_com,
            "MAE_cluster_common": mae_c_com,
            "MAE_increase_common": (mae_c_com - mae_g_com) if len(u_com) else np.nan,
        })

    S.write_csv(pd.DataFrame(nbr_membership_rows), OUT_DIR / "global_top10_cluster_membership.csv")
    np_df = pd.DataFrame(np_user_rows)
    S.write_csv(np_df, OUT_DIR / "np10_per_target_user.csv")
    S.write_csv(np_df, S.FINAL_FOLDER / "R7_neighbor_preservation.csv")

    # NP@10 across every K in {5, 10, 15, 20, 30, 50} (for Q3.8)
    np_by_k = []
    for Kv in S.CLUSTER_K_GRID:
        lk = labels_tr_df[f"K{Kv}"].to_numpy(dtype=np.int32)
        vals_k = []
        cand_share = []
        for pos, u_row in enumerate(t_rows):
            cu = lk[u_row]
            g10 = select_topk_neighbors(ds_g[pos], ov_g[pos], 10)
            if g10.size > 0:
                vals_k.append(float(np.mean(lk[g10] == cu)))
            cand_share.append(100.0 * (int((lk == cu).sum()) - 1) / (srm_tr.m - 1))
        np_by_k.append({
            "K": int(Kv),
            "mean_NP_at_10": float(np.mean(vals_k)),
            "median_NP_at_10": float(np.median(vals_k)),
            "pct_users_zero_NP": float(100.0 * np.mean(np.asarray(vals_k) == 0.0)),
            "mean_candidate_pool_pct": float(np.mean(cand_share)),
        })
    np_k_df = pd.DataFrame(np_by_k)
    S.write_csv(np_k_df, OUT_DIR / "np10_across_K.csv")

    # Tasks 5-7: Five lowest-NP users & Spearman correlation between NP@10 and MAE increase
    lowest5 = np_df.sort_values(["NP_at_10", "target_user"], ascending=[True, True], kind="stable").head(5).copy()
    S.write_csv(lowest5, OUT_DIR / "five_lowest_np_users.csv")
    valid_sp = np_df.dropna(subset=["MAE_increase_common"])
    sp_np_err = stats.spearmanr(valid_sp["NP_at_10"], valid_sp["MAE_increase_common"])

    # Fig 20: Centered-bin histogram of NP@10 (left) + NP@10 vs common-pair MAE increase (right)
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.8))
    centered_bins = np.linspace(-0.05, 1.05, 12)
    axes[0].hist(np_df["NP_at_10"], bins=centered_bins, color="#2b6cb0", edgecolor="black")
    axes[0].axvline(np_df["NP_at_10"].mean(), color="#c53030", ls="--", lw=1.6,
                    label=f"Mean NP@10 = {np_df['NP_at_10'].mean():.2f}")
    axes[0].set_xticks(np.round(np.linspace(0.0, 1.0, 11), 1))
    axes[0].set(title=f"Neighbor Preservation NP@10 (K = {K_sel}, 30 Targets)",
                xlabel="NP@10(u)", ylabel="# Target Users")
    axes[0].legend(fontsize=8.5)

    axes[1].scatter(valid_sp["NP_at_10"], valid_sp["MAE_increase_common"], color="#2b6cb0", s=40, alpha=0.8)
    axes[1].axhline(0.0, color="black", ls="-", lw=0.9)
    axes[1].set(title=f"NP@10 vs. Cluster MAE Increase (Spearman rho = {sp_np_err.statistic:.2f})",
                xlabel="NP@10(u)", ylabel="MAE(cluster) - MAE(global) on common pairs")
    S.export_plot(fig, OUT_DIR / "fig20_np10_analysis.png")

    # Tasks 8-9: Tune boundary relaxation (L nearest centroids, R max external neighbors) on validation
    srm_sub = build_split_matrix("subtrain")
    pairs_va = pd.read_csv(S.SPLITS_FOLDER / "target_valid_pairs.csv")
    labels_sub_df = pd.read_csv(KM_DIR / "cluster_labels_subtrain.csv").set_index("user_id").loc[srm_sub.user_ids]
    lab_sub = labels_sub_df[f"K{K_sel}"].to_numpy(dtype=np.int32)
    cent_sub = np.load(KM_DIR / f"centroids_valid_K{K_sel}.npy")
    Z_sub, _, _ = standardize_zscore(build_user_feature_matrix(srm_sub))
    t_rows_sub = np.array([srm_sub.u_to_row[int(u)] for u in t_uids], dtype=np.int32)

    val_grid = []
    for L_cand in (1, 2, 3):
        for R_cand in (5, 10, 20):
            pr_rv, own_v, cross_v, tot_v, sim_sv, pred_sv, tot_sv = benchmark_relaxed_online(
                srm_sub, pairs_va, t_rows_sub, lab_sub, cent_sub, Z_sub, mc_cfg, L_cand, R_cand, repeats=1
            )
            sc_rv = score_predictions(pr_rv, f"relaxed L={L_cand} R={R_cand}")
            val_grid.append({
                "L": L_cand,
                "R": R_cand,
                **sc_rv,
                "own_cluster_comparisons": own_v,
                "cross_cluster_comparisons": cross_v,
                "total_online_comparisons": tot_v,
            })
    val_rel_df = pd.DataFrame(val_grid)
    S.write_csv(val_rel_df, OUT_DIR / "relaxation_validation_grid.csv")

    # Select lowest-MAE validation relaxation variant within 5 pp of max relaxed coverage (tie-break: fewer comparisons)
    max_rcov = float(val_rel_df["coverage_pct"].max())
    elig_rel = val_rel_df[val_rel_df["coverage_pct"] >= max_rcov - 5.0 - 1e-9].sort_values(
        ["MAE", "total_online_comparisons"], ascending=[True, True], kind="stable"
    )
    win_rel = elig_rel.iloc[0]
    L_sel, R_sel = int(win_rel["L"]), int(win_rel["R"])
    S.write_json({"K": K_sel, "L": L_sel, "R": R_sel}, OUT_DIR / "selected_relaxation.json")

    # Evaluate Global, Strict Cluster, and Selected Boundary-Relaxed on Test Set
    cent_tr = np.load(KM_DIR / f"centroids_test_K{K_sel}.npy")
    Z_tr, _, _ = standardize_zscore(build_user_feature_matrix(srm_tr))

    pr_g_te, comps_g, sim_g, pred_g, tot_g = benchmark_ub_online(srm_tr, pairs_te, t_rows, None, mc_cfg)
    pr_s_te, comps_s, sim_s, pred_s, tot_s = benchmark_ub_online(srm_tr, pairs_te, t_rows, lab_sel, mc_cfg)
    pr_r_te, own_r, cross_r, comps_r, sim_r, pred_r, tot_r = benchmark_relaxed_online(
        srm_tr, pairs_te, t_rows, lab_sel, cent_tr, Z_tr, mc_cfg, L_sel, R_sel
    )
    S.write_csv(pr_r_te, OUT_DIR / f"predictions_test_relaxed_K{K_sel}_L{L_sel}_R{R_sel}.csv")

    # Compute effective NP@10 recovered by boundary relaxation
    recov_np = []
    for pos, u_row in enumerate(t_rows):
        c_own = int(lab_sel[u_row])
        d_c = np.sum((cent_tr - Z_tr[u_row]) ** 2, axis=1)
        d_c[c_own] = np.inf
        near_c = set(np.argsort(d_c)[:L_sel].tolist()) | {c_own}
        g10 = select_topk_neighbors(ds_g[pos], ov_g[pos], 10)
        in_pool = [v for v in g10 if int(lab_sel[v]) in near_c]
        ext_in_g10 = [v for v in in_pool if int(lab_sel[v]) != c_own][:R_sel]
        own_in_g10 = [v for v in in_pool if int(lab_sel[v]) == c_own]
        recov_np.append((len(own_in_g10) + len(ext_in_g10)) / 10.0)

    lbl_g = "Global MC"
    lbl_s = f"Strict Cluster (K={K_sel})"
    lbl_r = f"Boundary-Relaxed (K={K_sel}, L={L_sel}, R={R_sel})"
    svr_df = pd.DataFrame([
        {**score_predictions(pr_g_te, lbl_g), "NP_at_10": 1.0, "own_comparisons": comps_g, "cross_comparisons": 0,
         "online_comparisons_30_targets": comps_g, "online_sim_seconds": sim_g, "online_pred_seconds": pred_g, "online_seconds": tot_g},
        {**score_predictions(pr_s_te, lbl_s), "NP_at_10": float(np_df["NP_at_10"].mean()), "own_comparisons": comps_s, "cross_comparisons": 0,
         "online_comparisons_30_targets": comps_s, "online_sim_seconds": sim_s, "online_pred_seconds": pred_s, "online_seconds": tot_s},
        {**score_predictions(pr_r_te, lbl_r), "NP_at_10": float(np.mean(recov_np)), "own_comparisons": own_r, "cross_comparisons": cross_r,
         "online_comparisons_30_targets": comps_r, "online_sim_seconds": sim_r, "online_pred_seconds": pred_r, "online_seconds": tot_r},
    ]).merge(score_common_subset({lbl_g: pr_g_te, lbl_s: pr_s_te, lbl_r: pr_r_te}), on="config")
    S.write_csv(svr_df, OUT_DIR / "strict_vs_relaxed_test.csv")

    # Fig 21: Strict vs Relaxed vs Global bar comparison
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.6))
    short_names = ["Global", "Strict Cluster", "Relaxed Cluster"]
    cols_3 = ["#2b6cb0", "#c53030", "#2f855a"]
    axes[0].bar(short_names, svr_df["MAE"], color=cols_3, width=0.52)
    axes[0].set(title="Test MAE (own predicted)", ylabel="MAE")
    axes[1].bar(short_names, svr_df["coverage_pct"], color=cols_3, width=0.52)
    axes[1].set(title="Prediction Coverage (%)", ylabel="Coverage (%)")
    axes[2].bar(short_names, svr_df["online_comparisons_30_targets"], color=cols_3, width=0.52)
    axes[2].set(title="Online Similarity Comparisons", ylabel="# Pairwise Comparisons")
    S.export_plot(fig, OUT_DIR / "fig21_strict_vs_relaxed.png")

    # Q3.5 & Q3.7 supporting numbers
    sr_merge = pr_s_te.merge(pr_r_te, on=["user_id", "item_id", "rating"], suffixes=("_strict", "_rel")).dropna(
        subset=["pred_strict", "pred_rel"]
    )
    e_s = (sr_merge["rating"] - sr_merge["pred_strict"]).abs()
    e_r = (sr_merge["rating"] - sr_merge["pred_rel"]).abs()

    u_imp, u_wor = 0, 0
    for _, grp in sr_merge.groupby("user_id"):
        ms = float((grp["rating"] - grp["pred_strict"]).abs().mean())
        mr = float((grp["rating"] - grp["pred_rel"]).abs().mean())
        if mr < ms - 1e-9:
            u_imp += 1
        elif mr > ms + 1e-9:
            u_wor += 1

    # Q3.5 concrete example: cross-cluster pair with higher discounted MC than max same-cluster neighbor
    pos0 = 0
    u0_row = t_rows[pos0]
    c0 = lab_sel[u0_row]
    same_m0 = (lab_sel == c0) & (np.arange(srm_tr.m) != u0_row)
    diff_m0 = lab_sel != c0
    best_same_v = int(np.nanargmax(np.where(same_m0, ds_g[pos0], -np.inf)))
    best_diff_v = int(np.nanargmax(np.where(diff_m0, ds_g[pos0], -np.inf)))

    S.write_json({
        "K_selected": K_sel,
        "n_excluded_empty_global_neighborhood": int(n_excluded_empty_global),
        "mean_NP_at_10": float(np_df["NP_at_10"].dropna().mean()),
        "median_NP_at_10": float(np_df["NP_at_10"].dropna().median()),
        "n_zero_NP_targets": int((np_df["NP_at_10"] == 0).sum()),
        "expected_random_NP": float(np_k_df.loc[np_k_df["K"] == K_sel, "mean_candidate_pool_pct"].iloc[0] / 100.0),
        "spearman_NP_vs_MAE_increase": float(sp_np_err.statistic),
        "spearman_p": float(sp_np_err.pvalue),
        "selected_relaxation": {"L": L_sel, "R": R_sel, "recovered_NP_at_10": float(np.mean(recov_np))},
        "q35_example": {
            "target_user": int(t_uids[pos0]),
            "target_cluster": int(c0),
            "best_same_cluster_neighbor": int(srm_tr.user_ids[best_same_v]),
            "best_same_DS_MC": float(ds_g[pos0, best_same_v]),
            "best_diff_cluster_neighbor": int(srm_tr.user_ids[best_diff_v]),
            "best_diff_cluster": int(lab_sel[best_diff_v]),
            "best_diff_DS_MC": float(ds_g[pos0, best_diff_v]),
        },
        "q37_relaxation_outcomes": {
            "n_common_pairs": int(len(sr_merge)),
            "pairs_improved": int((e_r < e_s - 1e-9).sum()),
            "pairs_worsened": int((e_r > e_s + 1e-9).sum()),
            "pairs_unchanged": int((np.abs(e_r - e_s) <= 1e-9).sum()),
            "users_improved": u_imp,
            "users_worsened": u_wor,
        },
    }, OUT_DIR / "part2_s3_summary.json")
    print(f"Mean NP@10 (K={K_sel}) = {np_df['NP_at_10'].mean():.3f} | "
          f"Selected relaxation L={L_sel}, R={R_sel} -> recovered NP@10 = {np.mean(recov_np):.3f}")


if __name__ == "__main__":
    main()
