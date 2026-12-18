"""
AIE425 Intelligent Recommender Systems - Fall 2026/2027
Assignment 1: Neighborhood and Clustering-Based Collaborative Filtering
Group 21 Members:
  - Mahmoud Adel (223105471) - Team Leader - Track A
  - Esmail hamed (223105568) - Track B
  - Mohamed Adel (223105470) - Track C (Lead: Section 3 Part 1)
Module: section3_clustering_cf/kmeans/kmeans_cf_experiment.py

Implements Section THREE Part 1: Clustering Quality Versus Recommendation Quality
(Tasks 1-10 & Q3.1-Q3.4) on MovieLens 1M using from-scratch K-means, exact full-dataset
silhouette, and chord-distance elbow selection across K in {5, 10, 15, 20, 30, 50}.
Outputs: results/section3/kmeans/* and results/final/R6_kmeans_evaluation.csv
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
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
from utils.clustering_math import (
    build_user_feature_matrix,
    standardize_zscore,
    fit_kmeans,
    pairwise_euclidean_matrix,
    exact_silhouette_scores,
    chord_elbow_distances,
)

OUT_DIR = S.SEC3_FOLDER / "kmeans"


def get_mc_baseline_hyperparams() -> dict:
    """Retrieve the Mean-Centered Cosine (MC) beta and k selected on validation in Section 2."""
    sel_b = S.read_json(S.SEC2_FOLDER / "significance_weighting" / "user" / "selected_betas_user.json")
    best_u = S.read_json(S.SEC2_FOLDER / "best_user_config.json")
    b_str = sel_b["MC"]["beta"]
    return {
        "method": "MC",
        "beta_str": b_str,
        "beta": None if b_str == "none" else int(b_str),
        "k": int(best_u["best_k_per_method"]["MC"]),
    }


def benchmark_ub_online(
    srm,
    pairs_df: pd.DataFrame,
    t_rows: np.ndarray,
    labels: np.ndarray,
    mc_cfg: dict,
    repeats: int = S.BENCHMARK_REPEATS,
):
    """Benchmark 30 unbatched per-target-user online requests, separating similarity+selection from prediction."""
    sim_times, pred_times = [], []
    last_preds = None
    total_comps = 0

    pairs_by_u = {int(uid): grp for uid, grp in pairs_df.groupby("user_id")}
    if labels is None:
        global_views = prepare_candidate_views(srm, None, measures=("MC",))
        cluster_members = None
        cluster_views = None
    else:
        global_views = None
        n_cl = int(labels.max()) + 1
        cluster_members = {c: np.where(labels == c)[0] for c in range(n_cl)}
        cluster_views = {c: prepare_candidate_views(srm, cluster_members[c], measures=("MC",)) for c in range(n_cl)}

    full_ds_buf = np.full((1, srm.m), np.nan, dtype=np.float64)
    full_ov_buf = np.zeros((1, srm.m), dtype=np.float64)

    for rep in range(repeats):
        t_sim_acc = 0.0
        t_pred_acc = 0.0
        pred_chunks = []
        comps_run = 0
        for u_row in t_rows:
            uid = int(srm.user_ids[u_row])
            u_pairs = pairs_by_u.get(uid)
            if labels is None:
                cands = None
                c_views = global_views
                comps_run += (srm.m - 1)
            else:
                c_id = int(labels[u_row])
                cands = cluster_members[c_id]
                c_views = cluster_views[c_id]
                comps_run += max(int(len(cands)) - 1, 0)

            with S.StageWatch() as sw_s:
                sm = compute_user_similarities(srm, [u_row], cand_views=c_views, measures=("MC",))
                ds = apply_discount(sm["MC"], sm["n"], mc_cfg["beta"])
                if cands is not None:
                    top_local = select_topk_neighbors(ds[0], sm["n"][0], mc_cfg["k"], entity_ids=srm.user_ids[cands])
                    full_ds_buf[0, cands] = ds[0]
                    full_ov_buf[0, cands] = sm["n"][0]
                    full_ds = full_ds_buf
                    full_ov = full_ov_buf
                    nl = {int(u_row): cands[top_local]}
                else:
                    top_local = select_topk_neighbors(ds[0], sm["n"][0], mc_cfg["k"])
                    full_ds = ds
                    full_ov = sm["n"]
                    nl = {int(u_row): top_local}
            t_sim_acc += sw_s.wall

            if u_pairs is not None and len(u_pairs) > 0:
                with S.StageWatch() as sw_p:
                    pr_u = predict_ub_pairs(srm, u_pairs, {int(u_row): 0}, full_ds, full_ov, "MC", mc_cfg["k"], neighbor_lists=nl)
                t_pred_acc += sw_p.wall
                if rep == 0:
                    pred_chunks.append(pr_u)

            if cands is not None:
                full_ds_buf[0, cands] = np.nan
                full_ov_buf[0, cands] = 0.0

        sim_times.append(t_sim_acc)
        pred_times.append(t_pred_acc)
        if rep == 0:
            total_comps = comps_run
            last_preds = pd.concat(pred_chunks, ignore_index=True).sort_values(["user_id", "item_id"], kind="stable").reset_index(drop=True)

    med_sim = float(np.median(sim_times))
    med_pred = float(np.median(pred_times))
    return last_preds, total_comps, med_sim, med_pred, med_sim + med_pred


def _describe_cluster(z_centroid: np.ndarray) -> str:
    tags = []
    names = [("generous", "strict"), ("high-activity", "low-activity"), ("polarized-SD", "consistent-SD")]
    for val, (hi_lbl, lo_lbl) in zip(z_centroid, names):
        if val >= 0.50:
            tags.append(hi_lbl)
        elif val <= -0.50:
            tags.append(lo_lbl)
    return ", ".join(tags) if tags else "moderate / average behavior"


def main():
    S.section_header("SECTION 3 - PART 1: K-Means User Clustering vs. CF Quality")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    mc_cfg = get_mc_baseline_hyperparams()
    targets = read_target_users()
    t_uids = targets["user_id"].to_numpy(dtype=np.int32)

    stages = {
        "valid": (build_split_matrix("subtrain"), pd.read_csv(S.SPLITS_FOLDER / "target_valid_pairs.csv")),
        "test": (build_split_matrix("train"), pd.read_csv(S.SPLITS_FOLDER / "target_test_pairs.csv")),
    }

    km_rows = []
    solutions = {"valid": {}, "test": {}}

    for st_name, (srm, _) in stages.items():
        X = build_user_feature_matrix(srm)
        Z, mu, sigma = standardize_zscore(X)
        if st_name == "test":
            std_df = pd.DataFrame({
                "feature": ["mean_rating (r_bar_u)", "log_activity (log(1 + n_u))", "rating_sd (s_u)"],
                "population_mean_mu": mu,
                "population_sd_sigma": sigma,
                "z_mean_after": Z.mean(axis=0),
                "z_sd_after": np.sqrt(np.mean(Z ** 2, axis=0)),
            })
            S.write_csv(std_df, OUT_DIR / "feature_standardization_params.csv")
            feat_df = pd.DataFrame({
                "user_id": srm.user_ids,
                "mean_rating": X[:, 0],
                "log1p_n": X[:, 1],
                "rating_sd": X[:, 2],
                "n_train": srm.user_counts,
                "z_mean": Z[:, 0],
                "z_log1p_n": Z[:, 1],
                "z_sd": Z[:, 2],
            })
            S.write_csv(feat_df, OUT_DIR / "user_features_train.csv")

        with S.StageWatch() as sw_dist:
            dist_mat = pairwise_euclidean_matrix(Z)

        for K in S.CLUSTER_K_GRID:
            with S.StageWatch() as sw_fit:
                sol = fit_kmeans(Z, K, seed=S.RANDOM_SEED)
            with S.StageWatch() as sw_sil:
                sil_pts = exact_silhouette_scores(dist_mat, sol["labels"], K)
            sol["sil_points"] = sil_pts
            sol["silhouette"] = float(sil_pts.mean())
            sol["X"] = X
            sol["Z"] = Z
            solutions[st_name][K] = sol

            sizes = sol["sizes"]
            km_rows.append({
                "stage": st_name,
                "K": int(K),
                "WCSS": sol["wcss"],
                "silhouette": sol["silhouette"],
                "min_cluster_size": int(sizes.min()),
                "max_cluster_size": int(sizes.max()),
                "median_cluster_size": float(np.median(sizes)),
                "iterations": int(sol["iterations"]),
                "fit_seconds_10_restarts": sw_fit.wall,
                "silhouette_seconds": sw_sil.wall + sw_dist.wall / len(S.CLUSTER_K_GRID),
                "cluster_sizes": ";".join(str(int(x)) for x in sizes),
            })
            np.save(OUT_DIR / f"centroids_{st_name}_K{K}.npy", sol["centroids"])

    km_df = pd.DataFrame(km_rows)
    # Add normalized chord-distance elbow metric per stage
    elbow_map = {}
    for st_name in ("valid", "test"):
        sub = km_df[km_df["stage"] == st_name].sort_values("K")
        eb = chord_elbow_distances(sub["K"].to_numpy(), sub["WCSS"].to_numpy())
        elbow_map[st_name] = eb
    km_df["elbow_chord_distance"] = [elbow_map[r.stage]["distances"][int(r.K)] for _, r in km_df.iterrows()]
    S.write_csv(km_df, OUT_DIR / "kmeans_results.csv")
    S.write_csv(km_df[km_df["stage"] == "test"], S.FINAL_FOLDER / "R6_kmeans_evaluation.csv")

    # Save cluster labels across all K for subtrain and train
    for st_name, out_name in (("valid", "cluster_labels_subtrain.csv"), ("test", "cluster_labels_train.csv")):
        srm_s = stages[st_name][0]
        lbl_df = pd.DataFrame({"user_id": srm_s.user_ids})
        for K in S.CLUSTER_K_GRID:
            lbl_df[f"K{K}"] = solutions[st_name][K]["labels"]
        S.write_csv(lbl_df, OUT_DIR / out_name)

    # Task 6: Select K using elbow method and silhouette on training features (and check validation)
    eb_test = elbow_map["test"]["elbow_K"]
    km_test = km_df[km_df["stage"] == "test"].sort_values("K").reset_index(drop=True)
    best_sil_row = km_test.sort_values("silhouette", ascending=False).iloc[0]
    K_best_sil = int(best_sil_row["K"])
    km_valid = km_df[km_df["stage"] == "valid"].set_index("K")
    K_selected = int(elbow_map["valid"]["elbow_K"])  # Lock geometry on subtrain, before test evaluation
    K_valid_best_sil = int(km_valid["silhouette"].idxmax())

    # Fig 17: Elbow curve & Silhouette score vs K
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.7))
    axes[0].plot(km_test["K"], km_test["WCSS"], "o-", color="#2b6cb0", lw=2.0, label="WCSS")
    axes[0].axvline(K_selected, color="#c53030", ls="--", lw=1.3, label=f"Elbow K = {K_selected}")
    axes[0].set(title="K-Means Elbow Curve (WCSS vs. K)", xlabel="Number of Clusters K", ylabel="Within-Cluster Sum of Squares")
    axes[0].set_xticks(S.CLUSTER_K_GRID)
    axes[0].legend(fontsize=8)

    axes[1].plot(km_test["K"], km_test["silhouette"], "s-", color="#2f855a", lw=2.0, label="Exact Silhouette (m=6,040)")
    axes[1].axvline(K_best_sil, color="#dd6b20", ls=":", lw=1.4, label=f"Max Silhouette K = {K_best_sil}")
    axes[1].axvline(K_selected, color="#c53030", ls="--", lw=1.3, label=f"Selected Elbow K = {K_selected}")
    axes[1].set(title="Exact Full-Dataset Silhouette Score vs. K", xlabel="Number of Clusters K", ylabel="Mean Silhouette Score")
    axes[1].set_xticks(S.CLUSTER_K_GRID)
    axes[1].legend(fontsize=8)
    S.export_plot(fig, OUT_DIR / "fig17_elbow_and_silhouette.png")

    # Task 7: Characterize clusters of selected K on train
    srm_tr, pairs_te = stages["test"]
    sol_sel = solutions["test"][K_selected]
    X_tr, Z_tr, lab_sel = sol_sel["X"], sol_sel["Z"], sol_sel["labels"]
    t_rows_tr = np.array([srm_tr.u_to_row[int(u)] for u in t_uids], dtype=np.int32)
    t_row_set = set(t_rows_tr.tolist())

    prof_rows = []
    for c in range(K_selected):
        idx_c = np.where(lab_sel == c)[0]
        prof_rows.append({
            "cluster": c,
            "n_users": int(len(idx_c)),
            "share_users_pct": float(100.0 * len(idx_c) / srm_tr.m),
            "mean_rating": float(X_tr[idx_c, 0].mean()),
            "mean_n_ratings": float(srm_tr.user_counts[idx_c].mean()),
            "median_n_ratings": float(np.median(srm_tr.user_counts[idx_c])),
            "mean_rating_sd": float(X_tr[idx_c, 2].mean()),
            "mean_silhouette": float(sol_sel["sil_points"][idx_c].mean()),
            "n_target_users": int(sum(1 for r in idx_c if int(r) in t_row_set)),
            "behavior_profile": _describe_cluster(sol_sel["centroids"][c]),
        })
    prof_df = pd.DataFrame(prof_rows)
    S.write_csv(prof_df, OUT_DIR / f"cluster_profiles_K{K_selected}.csv")

    # Fig 18: 2-panel scatter of users colored by cluster with centroid ID annotations
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3))
    cmap = plt.get_cmap("tab20")
    cols_pt = [cmap(c % 20) for c in lab_sel]
    axes[0].scatter(X_tr[:, 0], srm_tr.user_counts, c=cols_pt, s=7, alpha=0.45)
    axes[0].set_yscale("log")
    axes[0].set(title=f"User Clusters (K = {K_selected}): Mean Rating vs. Activity",
                xlabel="Training Mean Rating", ylabel="# Training Ratings (log scale)")
    axes[1].scatter(X_tr[:, 0], X_tr[:, 2], c=cols_pt, s=7, alpha=0.45)
    axes[1].set(title=f"User Clusters (K = {K_selected}): Mean Rating vs. Rating SD",
                xlabel="Training Mean Rating", ylabel="Training Rating Standard Deviation")

    for c in range(K_selected):
        idx_c = np.where(lab_sel == c)[0]
        mx = float(X_tr[idx_c, 0].mean())
        my_cnt = float(np.exp(np.mean(np.log(np.maximum(srm_tr.user_counts[idx_c], 1)))))
        my_sd = float(X_tr[idx_c, 2].mean())
        bbox_kw = dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="black", alpha=0.88, lw=0.7)
        axes[0].text(mx, my_cnt, str(c), fontsize=7.5, fontweight="bold", ha="center", va="center", bbox=bbox_kw)
        axes[1].text(mx, my_sd, str(c), fontsize=7.5, fontweight="bold", ha="center", va="center", bbox=bbox_kw)
    S.export_plot(fig, OUT_DIR / "fig18_cluster_scatter.png")

    # Tasks 8-10: Run within-cluster MC CF on validation & test across all K and compare with global MC CF
    cf_rows = {"valid": [], "test": []}
    test_pred_map = {}

    for st_name, (srm_s, pairs_s) in stages.items():
        t_rows_s = np.array([srm_s.u_to_row[int(u)] for u in t_uids], dtype=np.int32)
        pr_g, comps_g, sim_s_g, pred_s_g, tot_s_g = benchmark_ub_online(srm_s, pairs_s, t_rows_s, None, mc_cfg)
        sc_g = score_predictions(pr_g, "global MC")
        cf_rows[st_name].append({
            "model": "global",
            "K": np.nan,
            **sc_g,
            "online_similarity_computations": comps_g,
            "online_sim_seconds": sim_s_g,
            "online_pred_seconds": pred_s_g,
            "online_seconds": tot_s_g,
            "silhouette": np.nan,
        })
        if st_name == "test":
            test_pred_map["global MC"] = pr_g
            S.write_csv(pr_g, OUT_DIR / "predictions_test_global_MC.csv")

        for K in S.CLUSTER_K_GRID:
            lab_k = solutions[st_name][K]["labels"]
            pr_k, comps_k, sim_s_k, pred_s_k, tot_s_k = benchmark_ub_online(srm_s, pairs_s, t_rows_s, lab_k, mc_cfg)
            lbl_k = f"cluster K={K}"
            sc_k = score_predictions(pr_k, lbl_k)
            cf_rows[st_name].append({
                "model": "strict_cluster",
                "K": int(K),
                **sc_k,
                "online_similarity_computations": comps_k,
                "online_sim_seconds": sim_s_k,
                "online_pred_seconds": pred_s_k,
                "online_seconds": tot_s_k,
                "silhouette": solutions[st_name][K]["silhouette"],
            })
            if st_name == "test":
                test_pred_map[lbl_k] = pr_k
                if K == K_selected:
                    S.write_csv(pr_k, OUT_DIR / f"predictions_test_cluster_K{K}.csv")

    cf_val_df = pd.DataFrame(cf_rows["valid"])
    cf_te_df = pd.DataFrame(cf_rows["test"])
    cm_te = score_common_subset(test_pred_map)
    cf_te_df = cf_te_df.merge(cm_te, on="config")
    g_cov_te = float(cf_te_df.iloc[0]["coverage_pct"])
    cf_te_df["coverage_change_vs_global_pp"] = cf_te_df["coverage_pct"] - g_cov_te

    S.write_csv(cf_val_df, OUT_DIR / "cluster_cf_vs_global_valid.csv")
    S.write_csv(cf_te_df, OUT_DIR / "cluster_cf_vs_global_test.csv")

    # K-selection justification table combining clustering criteria & CF accuracy
    cl_val_only = cf_val_df[cf_val_df["model"] == "strict_cluster"].set_index("K")
    cl_te_only = cf_te_df[cf_te_df["model"] == "strict_cluster"].set_index("K")
    win_cf_val, _ = pick_validation_winner(cf_val_df[cf_val_df["model"] == "strict_cluster"])

    just_rows = []
    m_tot = srm_tr.m
    c_glob = m_tot * (m_tot - 1) // 2
    for _, kr in km_test.iterrows():
        Kv = int(kr["K"])
        szs = solutions["test"][Kv]["sizes"].astype(np.int64)
        c_cl = int(np.sum(szs * (szs - 1) // 2))
        just_rows.append({
            "K": Kv,
            "subtrain_WCSS": float(km_valid.loc[Kv, "WCSS"]),
            "subtrain_silhouette": float(km_valid.loc[Kv, "silhouette"]),
            "subtrain_elbow_chord_distance": float(km_valid.loc[Kv, "elbow_chord_distance"]),
            "WCSS": float(kr["WCSS"]),
            "silhouette": float(kr["silhouette"]),
            "elbow_chord_distance": float(kr["elbow_chord_distance"]),
            "pair_reduction_factor": float(c_glob / max(c_cl, 1)),
            "valid_coverage_pct": float(cl_val_only.loc[Kv, "coverage_pct"]),
            "valid_MAE": float(cl_val_only.loc[Kv, "MAE"]),
            "test_coverage_pct": float(cl_te_only.loc[Kv, "coverage_pct"]),
            "test_MAE": float(cl_te_only.loc[Kv, "MAE"]),
        })
    S.write_csv(pd.DataFrame(just_rows), OUT_DIR / "k_selection_justification.csv")
    S.write_json({
        "selected_K": K_selected,
        "elbow_K": K_selected,
        "selection_split": "subtrain",
        "subtrain_best_silhouette_K": K_valid_best_sil,
        "refit_elbow_K": int(eb_test),
        "best_silhouette_K": K_best_sil,
        "best_silhouette_value": float(best_sil_row["silhouette"]),
        "selected_K_silhouette": float(solutions["test"][K_selected]["silhouette"]),
        "cf_validation_rule_K": int(win_cf_val["K"]),
    }, OUT_DIR / "selected_K.json")

    # Fig 19: Cluster CF MAE, Coverage, and Silhouette vs MAE
    sub_cl = cf_te_df[cf_te_df["model"] == "strict_cluster"].sort_values("K")
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 3.7))
    axes[0].plot(sub_cl["K"], sub_cl["MAE"], "o-", color="#2b6cb0", label="Strict Cluster CF")
    axes[0].axhline(cf_te_df.iloc[0]["MAE"], color="#c53030", ls="--", label=f"Global MC ({cf_te_df.iloc[0]['MAE']:.3f})")
    axes[0].set(title="Test MAE vs. K", xlabel="K", ylabel="MAE")
    axes[0].set_xticks(S.CLUSTER_K_GRID)
    axes[0].legend(fontsize=8)

    axes[1].plot(sub_cl["K"], sub_cl["coverage_pct"], "s-", color="#2f855a", label="Strict Cluster CF")
    axes[1].axhline(g_cov_te, color="#c53030", ls="--", label=f"Global MC ({g_cov_te:.1f}%)")
    axes[1].set(title="Test Coverage vs. K", xlabel="K", ylabel="Coverage (%)")
    axes[1].set_xticks(S.CLUSTER_K_GRID)
    axes[1].legend(fontsize=8)

    axes[2].scatter(sub_cl["silhouette"], sub_cl["MAE"], s=55, color="#805ad5")
    for _, r_ in sub_cl.iterrows():
        axes[2].annotate(f"K={int(r_['K'])}", (r_["silhouette"], r_["MAE"]),
                         xytext=(4, 3), textcoords="offset points", fontsize=8)
    axes[2].set(title="Silhouette Score vs. Test MAE", xlabel="Mean Silhouette Score", ylabel="Test MAE")
    S.export_plot(fig, OUT_DIR / "fig19_cluster_cf_vs_K.png")

    # Q3.2 & Q3.3 quantitative evidence (excluding self-pairs!)
    sims_all = compute_user_similarities(srm_tr, t_rows_tr, measures=("MC", "PC"))
    self_mask = t_rows_tr[:, None] == np.arange(srm_tr.m)[None, :]
    same_cluster = (lab_sel[t_rows_tr][:, None] == lab_sel[None, :]) & (~self_mask)
    diff_cluster = (~same_cluster) & (~self_mask)

    pc_m = sims_all["PC"]
    pc_def = ~np.isnan(pc_m)
    same_pc = same_cluster & pc_def
    diff_pc = diff_cluster & pc_def

    ov_m = sims_all["n"]
    nt_m = srm_tr.user_counts[t_rows_tr][:, None]
    nc_m = srm_tr.user_counts[None, :]
    jac_m = ov_m / np.maximum(nt_m + nc_m - ov_m, 1)

    part1_s3_summary = {
        "mc_hyperparams": mc_cfg,
        "selected_K": K_selected,
        "best_silhouette_K": K_best_sil,
        "q32_within_vs_across_PC": {
            "n_defined_same_cluster": int(same_pc.sum()),
            "pct_negative_same_cluster": float(100.0 * (pc_m[same_pc] < 0).mean()),
            "min_PC_same_cluster": float(pc_m[same_pc].min()),
            "pct_negative_other_clusters": float(100.0 * (pc_m[diff_pc] < 0).mean()),
        },
        "q33_overlap_same_vs_other": {
            "mean_corated_same_cluster": float(ov_m[same_cluster].mean()),
            "mean_corated_other_clusters": float(ov_m[diff_cluster].mean()),
            "mean_jaccard_same_cluster": float(jac_m[same_cluster].mean()),
            "mean_jaccard_other_clusters": float(jac_m[diff_cluster].mean()),
        },
    }
    S.write_json(part1_s3_summary, OUT_DIR / "part1_s3_summary.json")
    print(f"Selected K={K_selected} (elbow={K_selected}, best_sil K={K_best_sil}) | "
          f"Same-cluster neg PC = {part1_s3_summary['q32_within_vs_across_PC']['pct_negative_same_cluster']:.1f}%")


if __name__ == "__main__":
    main()
