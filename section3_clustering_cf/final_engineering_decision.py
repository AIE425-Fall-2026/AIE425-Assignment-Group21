"""
AIE425 Intelligent Recommender Systems - Fall 2026/2027
Assignment 1: Neighborhood and Clustering-Based Collaborative Filtering
Group 21 Members:
  - Mahmoud Adel (223105471) - Team Leader - Track A
  - Esmail hamed (223105568) - Track B
  - Mohamed Adel (223105470) - Track C
Module: section3_clustering_cf/final_engineering_decision.py (Track D - Whole Group)

Implements Section THREE Part 4: Final Engineering Decision (Tasks 1-4), Consolidated
Deliverables R9 & R10, and results/confidence_record.json.
Benchmarks all four candidate architectures under identical evaluation and unbatched 30-request
online serving granularity on validation (for leak-free architecture selection) and on the fixed
1,254-pair test set with 2,000-resample bootstrap 95% confidence intervals (seed = 425).
"""
import hashlib
import platform
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent / "kmeans"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "neighbor_preservation"))
from utils import settings as S
from utils.sparse_matrix import build_split_matrix, read_target_users
from utils.cf_math import (
    prepare_candidate_views,
    compute_user_similarities,
    compute_item_adjusted_cosine,
    apply_discount,
    select_topk_neighbors,
    predict_ub_pairs,
    predict_ib_pairs,
    score_predictions,
    score_common_subset,
)
from utils.clustering_math import build_user_feature_matrix, standardize_zscore
from kmeans_cf_experiment import get_mc_baseline_hyperparams, benchmark_ub_online
from missing_neighbor_study import benchmark_relaxed_online

BOOTSTRAP_DRAWS = 2000
COVERAGE_TOLERANCE_PP = 5.0
PRACTICAL_MAE_TOLERANCE = 0.01


def choose_architecture(val_df: pd.DataFrame):
    """Engineering selection on validation only: coverage floor, practical MAE band, then on-demand comparison cost.

    The MAE band is a practical decision threshold, not a statistical equivalence test.
    """
    out = val_df.copy()
    floor = float(out["coverage_pct"].max()) - COVERAGE_TOLERANCE_PP
    out["coverage_eligible"] = out["coverage_pct"] >= floor - 1e-9
    best = float(out.loc[out["coverage_eligible"], "MAE"].min())
    ceiling = best + PRACTICAL_MAE_TOLERANCE
    out["within_practical_MAE_band"] = out["coverage_eligible"] & (out["MAE"] <= ceiling + 1e-12)
    eligible = out[out["within_practical_MAE_band"]].sort_values(
        ["online_similarity_computations_30_targets", "coverage_pct", "MAE", "config"],
        ascending=[True, False, True, True], kind="stable")
    winner = str(eligible.iloc[0]["config"])
    out["recommended"] = out["config"] == winner
    return out, winner, floor, ceiling



def _md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _benchmark_ib_30_requests(
    srm,
    pairs_df: pd.DataFrame,
    t_rows: np.ndarray,
    beta_val,
    k_val: int,
    repeats: int = S.BENCHMARK_REPEATS,
):
    """Benchmark on-demand item-based CF across 30 arriving user requests (fair 30-request granularity).

    Within the 30-request online stream, item neighborhoods computed during an earlier request are cached
    so each unique requested item (856 on test) is compared against all n - 1 candidate items exactly once,
    matching online_comps = len(req_unique_items) * (n - 1) 1-to-1.
    """
    csc_bundle = (srm.C.tocsc(), srm.M_csc, srm.C_sq.tocsc())
    pairs_by_u = {int(uid): grp for uid, grp in pairs_df.groupby("user_id")}
    req_unique_items = np.sort(pairs_df["item_id"].unique())
    online_comps = int(len(req_unique_items) * (srm.n - 1))

    sim_times, pred_times = [], []
    last_preds = None

    for rep in range(repeats):
        t_sim = 0.0
        t_pred = 0.0
        chunks = []
        ds_cache = {}
        ov_cache = {}
        il_cache = {}
        for u_row in t_rows:
            uid = int(srm.user_ids[u_row])
            u_pairs = pairs_by_u.get(uid)
            if u_pairs is None or len(u_pairs) == 0:
                continue
            u_item_ids = np.sort(u_pairs["item_id"].unique())
            u_cols = np.array([srm.i_to_col[int(i)] for i in u_item_ids], dtype=np.int32)
            col_to_pos = {int(c): p for p, c in enumerate(u_cols)}

            with S.StageWatch() as sw_s:
                unseen = np.array([int(c) for c in u_cols if int(c) not in il_cache], dtype=np.int32)
                if len(unseen) > 0:
                    ib_new = compute_item_adjusted_cosine(srm, unseen, csc_bundle=csc_bundle)
                    ds_new = apply_discount(ib_new["ACOS"], ib_new["n"], beta_val)
                    for p_n, c_n in enumerate(unseen):
                        c_int = int(c_n)
                        ds_cache[c_int] = ds_new[p_n]
                        ov_cache[c_int] = ib_new["n"][p_n]
                        il_cache[c_int] = select_topk_neighbors(ds_new[p_n], ib_new["n"][p_n], k_val)
                ds = np.vstack([ds_cache[int(c)] for c in u_cols])
                ov_u = np.vstack([ov_cache[int(c)] for c in u_cols])
                il = {int(c): il_cache[int(c)] for c in u_cols}
            t_sim += sw_s.wall

            with S.StageWatch() as sw_p:
                pr_u = predict_ib_pairs(srm, u_pairs, col_to_pos, ds, ov_u, k=k_val, item_Lists=il)
            t_pred += sw_p.wall
            if rep == 0:
                chunks.append(pr_u)

        sim_times.append(t_sim)
        pred_times.append(t_pred)
        if rep == 0:
            last_preds = pd.concat(chunks, ignore_index=True).sort_values(["user_id", "item_id"], kind="stable").reset_index(drop=True)

    med_sim = float(np.median(sim_times))
    med_pred = float(np.median(pred_times))
    return last_preds, online_comps, med_sim, med_pred, med_sim + med_pred


def _time_ib_all_pairs_offline(srm, beta_val, block_size: int = 300, repeats: int = 3) -> float:
    """Measure median CPU time for all unordered item-item Adjusted Cosine similarities."""
    csc_bundle = (srm.C.tocsc(), srm.M_csc, srm.C_sq.tocsc())
    n = srm.n
    runs = []
    for _ in range(repeats):
        with S.StageWatch() as sw:
            for start in range(0, n, block_size):
                t_cols = np.arange(start, min(start + block_size, n), dtype=np.int32)
                c_cols = np.arange(start, n, dtype=np.int32)
                ib = compute_item_adjusted_cosine(srm, t_cols, cand_cols=c_cols, csc_bundle=csc_bundle)
                _ = apply_discount(ib["ACOS"], ib["n"], beta_val)
        runs.append(max(sw.cpu, 1e-6))
    return float(np.median(runs))


def _bootstrap_mae_ci(pred_df: pd.DataFrame, rng: np.random.Generator):
    done = pred_df.dropna(subset=["pred"])
    errs = np.abs(done["rating"].to_numpy(dtype=np.float64) - done["pred"].to_numpy(dtype=np.float64))
    n = len(errs)
    idx = rng.integers(0, n, size=(BOOTSTRAP_DRAWS, n))
    means = errs[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _user_cluster_bootstrap_mae_ci(pred_df: pd.DataFrame, rng: np.random.Generator):
    """User-level cluster bootstrap CI resampling the 30 target users with replacement."""
    done = pred_df.dropna(subset=["pred"]).copy()
    done["abs_err"] = (done["rating"] - done["pred"]).abs()
    by_u = [grp["abs_err"].to_numpy(dtype=np.float64) for _, grp in done.groupby("user_id")]
    u_sums = np.array([arr.sum() for arr in by_u], dtype=np.float64)
    u_cnts = np.array([len(arr) for arr in by_u], dtype=np.float64)
    m_u = len(by_u)
    idx = rng.integers(0, m_u, size=(BOOTSTRAP_DRAWS, m_u))
    means = u_sums[idx].sum(axis=1) / np.maximum(u_cnts[idx].sum(axis=1), 1.0)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    S.section_header("SECTION 3 - PART 4: Final Engineering Decision (R9, R10 & Confidence Record)")

    best_ub = S.read_json(S.SEC2_FOLDER / "best_user_config.json")
    best_ib = S.read_json(S.SEC2_FOLDER / "best_item_config.json")
    mc_cfg = get_mc_baseline_hyperparams()
    K_sel = int(S.read_json(S.SEC3_FOLDER / "kmeans" / "selected_K.json")["selected_K"])
    rel_cfg = S.read_json(S.SEC3_FOLDER / "neighbor_preservation" / "selected_relaxation.json")
    L_sel, R_sel = int(rel_cfg["L"]), int(rel_cfg["R"])
    comp_k = pd.read_csv(S.SEC3_FOLDER / "complexity" / "complexity_by_K.csv").set_index("K")
    ck_row = comp_k.loc[K_sel]

    targets = read_target_users()
    t_uids = targets["user_id"].to_numpy(dtype=np.int32)

    lbl_ub = f"Global user-based CF ({best_ub['method']}, beta={best_ub['beta']}, k={best_ub['k']})"
    lbl_ib = f"Global item-based CF (ACOS, beta={best_ib['beta']}, k={best_ib['k']})"
    lbl_st = f"Strict clustering user CF (MC, K={K_sel})"
    lbl_rx = f"Boundary-relaxed clustering user CF (MC, K={K_sel}, L={L_sel}, R={R_sel})"

    ub_cfg_best = {
        "method": best_ub["method"],
        "beta": None if best_ub["beta"] == "none" else int(best_ub["beta"]),
        "k": int(best_ub["k"]),
    }
    ib_beta_val = None if best_ib["beta"] == "none" else int(best_ib["beta"])
    ib_k_val = int(best_ib["k"])

    # 1. Validation evaluation across all 4 approaches (for leak-free architecture decision)
    srm_sub = build_split_matrix("subtrain")
    pairs_va = pd.read_csv(S.SPLITS_FOLDER / "target_valid_pairs.csv")
    t_rows_sub = np.array([srm_sub.u_to_row[int(u)] for u in t_uids], dtype=np.int32)
    lab_sub = pd.read_csv(S.SEC3_FOLDER / "kmeans" / "cluster_labels_subtrain.csv").set_index("user_id").loc[
        srm_sub.user_ids, f"K{K_sel}"
    ].to_numpy(dtype=np.int32)
    cent_sub = np.load(S.SEC3_FOLDER / "kmeans" / f"centroids_valid_K{K_sel}.npy")
    Z_sub, _, _ = standardize_zscore(build_user_feature_matrix(srm_sub))

    def _eval_ub_general(srm_x, pairs_x, t_rows_x, cfg_x, repeats=1):
        pairs_by_u = {int(uid): grp for uid, grp in pairs_x.groupby("user_id")}
        global_views = prepare_candidate_views(srm_x, None, measures=(cfg_x["method"],))
        sim_ts, pred_ts = [], []
        out_p = None
        for rep in range(repeats):
            ts, tp = 0.0, 0.0
            ch = []
            for u_row in t_rows_x:
                uid = int(srm_x.user_ids[u_row])
                up = pairs_by_u.get(uid)
                with S.StageWatch() as sw1:
                    sm = compute_user_similarities(srm_x, [u_row], cand_views=global_views, measures=(cfg_x["method"],))
                    ds = apply_discount(sm[cfg_x["method"]], sm["n"], cfg_x["beta"])
                    nl = {int(u_row): select_topk_neighbors(ds[0], sm["n"][0], cfg_x["k"])}
                ts += sw1.wall
                if up is not None and len(up):
                    with S.StageWatch() as sw2:
                        pu = predict_ub_pairs(srm_x, up, {int(u_row): 0}, ds, sm["n"], cfg_x["method"],
                                              k=cfg_x["k"], pc_mean_v=sm.get("PC_mean_v"), neighbor_lists=nl)
                    tp += sw2.wall
                    if rep == 0:
                        ch.append(pu)
            sim_ts.append(ts)
            pred_ts.append(tp)
            if rep == 0:
                out_p = pd.concat(ch, ignore_index=True).sort_values(["user_id", "item_id"], kind="stable").reset_index(drop=True)
        ms, mp = float(np.median(sim_ts)), float(np.median(pred_ts))
        return out_p, int(len(t_rows_x) * (srm_x.m - 1)), ms, mp, ms + mp

    pv_ub, cv_ub, _, _, _ = _eval_ub_general(srm_sub, pairs_va, t_rows_sub, ub_cfg_best, repeats=1)
    pv_ib, cv_ib, _, _, _ = _benchmark_ib_30_requests(srm_sub, pairs_va, t_rows_sub, ib_beta_val, ib_k_val, repeats=1)
    pv_st, cv_st, _, _, _ = benchmark_ub_online(srm_sub, pairs_va, t_rows_sub, lab_sub, mc_cfg, repeats=1)
    pv_rx, _, _, cv_rx, _, _, _ = benchmark_relaxed_online(
        srm_sub, pairs_va, t_rows_sub, lab_sub, cent_sub, Z_sub, mc_cfg, L_sel, R_sel, repeats=1
    )

    val_map = {lbl_ub: pv_ub, lbl_ib: pv_ib, lbl_st: pv_st, lbl_rx: pv_rx}
    for idx, (name, preds) in enumerate(val_map.items(), 1):
        S.write_csv(preds, S.FINAL_FOLDER / f"R9_predictions_valid_{idx}.csv")
    r9_val = pd.DataFrame([score_predictions(p, k_) for k_, p in val_map.items()]).merge(
        score_common_subset(val_map), on="config"
    )
    comparison_counts = {lbl_ub: cv_ub, lbl_ib: cv_ib, lbl_st: cv_st, lbl_rx: cv_rx}
    r9_val["online_similarity_computations_30_targets"] = r9_val["config"].map(comparison_counts).astype(int)
    r9_val, recommended_config, val_cov_floor, val_mae_ceiling = choose_architecture(r9_val)
    S.write_csv(r9_val, S.FINAL_FOLDER / "R9_final_comparison_valid.csv")

    # 2. Test evaluation & fair benchmarks across all 4 approaches
    srm_tr = build_split_matrix("train")
    pairs_te = pd.read_csv(S.SPLITS_FOLDER / "target_test_pairs.csv")
    t_rows_tr = np.array([srm_tr.u_to_row[int(u)] for u in t_uids], dtype=np.int32)
    lab_tr = pd.read_csv(S.SEC3_FOLDER / "kmeans" / "cluster_labels_train.csv").set_index("user_id").loc[
        srm_tr.user_ids, f"K{K_sel}"
    ].to_numpy(dtype=np.int32)
    cent_tr = np.load(S.SEC3_FOLDER / "kmeans" / f"centroids_test_K{K_sel}.npy")
    Z_tr, _, _ = standardize_zscore(build_user_feature_matrix(srm_tr))

    pt_ub, c_ub, sim_ub, pred_ub, tot_ub = _eval_ub_general(srm_tr, pairs_te, t_rows_tr, ub_cfg_best, repeats=S.BENCHMARK_REPEATS)
    pt_ib, c_ib, sim_ib, pred_ib, tot_ib = _benchmark_ib_30_requests(srm_tr, pairs_te, t_rows_tr, ib_beta_val, ib_k_val)
    pt_st, c_st, sim_st, pred_st, tot_st = benchmark_ub_online(srm_tr, pairs_te, t_rows_tr, lab_tr, mc_cfg)
    pt_rx, _, _, c_rx, sim_rx, pred_rx, tot_rx = benchmark_relaxed_online(
        srm_tr, pairs_te, t_rows_tr, lab_tr, cent_tr, Z_tr, mc_cfg, L_sel, R_sel
    )
    ib_offline_cpu = _time_ib_all_pairs_offline(srm_tr, ib_beta_val)

    test_map = {lbl_ub: pt_ub, lbl_ib: pt_ib, lbl_st: pt_st, lbl_rx: pt_rx}
    cm_test = score_common_subset(test_map).set_index("config")

    # Paired bootstrap CIs on common test pairs relative to recommended_config
    rng = np.random.default_rng(S.RANDOM_SEED)
    common_merged = None
    for idx, (nm, df_p) in enumerate(test_map.items()):
        sub_p = df_p[["user_id", "item_id", "rating", "pred"]].dropna(subset=["pred"]).rename(columns={"pred": nm})
        common_merged = sub_p if common_merged is None else common_merged.merge(
            sub_p[["user_id", "item_id", nm]], on=["user_id", "item_id"], how="inner"
        )
    rec_err_c = np.abs(common_merged["rating"].to_numpy() - common_merged[recommended_config].to_numpy())
    n_c = len(common_merged)
    boot_c_idx = rng.integers(0, n_c, size=(BOOTSTRAP_DRAWS, n_c))

    # Reuse canonical R8 online timings for MC user-based variants so R8 and R9 report identical stage runtimes
    if ub_cfg_best["method"] == "MC" and ub_cfg_best["beta"] == mc_cfg["beta"] and ub_cfg_best["k"] == mc_cfg["k"]:
        sim_ub, pred_ub, tot_ub = float(ck_row["online_sim_s_global"]), float(ck_row["online_pred_s_global"]), float(ck_row["online_total_s_global"])
    sim_st, pred_st, tot_st = float(ck_row["online_sim_s_strict"]), float(ck_row["online_pred_s_strict"]), float(ck_row["online_total_s_strict"])
    sim_rx, pred_rx, tot_rx = float(ck_row["online_sim_s_relaxed"]), float(ck_row["online_pred_s_relaxed"]), float(ck_row["online_total_s_relaxed"])

    specs_meta = {
        lbl_ub: (
            int(ck_row["C_global"]), c_ub, sim_ub, pred_ub, tot_ub, float(ck_row["offline_cpu_s_global"]),
            float(ck_row["memory_MB_global_dense"]),
            "Full O(m) candidate scan per online query; dense user matrix grows as O(m^2).",
        ),
        lbl_ib: (
            int(srm_tr.n * (srm_tr.n - 1) // 2), c_ib, sim_ib, pred_ib, tot_ib, ib_offline_cpu,
            float(8.0 * srm_tr.n * srm_tr.n / 1e6),
            "Smaller O(n^2) item matrix and high neighbor stability; rare movies rely on few common raters without discounting.",
        ),
        lbl_st: (
            int(ck_row["C_cluster"]), c_st, sim_st, pred_st, tot_st, float(ck_row["offline_cpu_s_strict"]),
            float(ck_row["memory_MB_strict_dense"]),
            f"Lowest online search cost, but excludes true global neighbors outside the target's behavior cluster (K={K_sel}).",
        ),
        lbl_rx: (
            int(ck_row["C_relaxed"]), c_rx, sim_rx, pred_rx, tot_rx, float(ck_row["offline_cpu_s_relaxed"]),
            float(ck_row["memory_MB_relaxed_dense"]),
            f"Recovers part of missing neighbors and coverage, but multiplies online comparisons relative to strict clustering.",
        ),
    }

    for idx, (name, preds) in enumerate(test_map.items(), 1):
        S.write_csv(preds, S.FINAL_FOLDER / f"R9_predictions_test_{idx}.csv")
    r9_rows = []
    for nm, df_p in test_map.items():
        sc = score_predictions(df_p, nm)
        ci_lo, ci_hi = _bootstrap_mae_ci(df_p, rng)
        uci_lo, uci_hi = _user_cluster_bootstrap_mae_ci(df_p, rng)
        if nm == recommended_config:
            diff_m, d_lo, d_hi = 0.0, 0.0, 0.0
        else:
            oth_err_c = np.abs(common_merged["rating"].to_numpy() - common_merged[nm].to_numpy())
            d_vec = oth_err_c - rec_err_c
            diff_m = float(d_vec.mean())
            d_boots = d_vec[boot_c_idx].mean(axis=1)
            d_lo, d_hi = float(np.percentile(d_boots, 2.5)), float(np.percentile(d_boots, 97.5))

        off_p, on_c, s_on, p_on, t_on, off_s, mem_mb, lim = specs_meta[nm]
        r9_rows.append({
            **sc,
            "MAE_CI95_low": ci_lo,
            "MAE_CI95_high": ci_hi,
            "MAE_user_cluster_CI95_low": uci_lo,
            "MAE_user_cluster_CI95_high": uci_hi,
            "n_common_pairs": int(cm_test.loc[nm, "n_common_pairs"]),
            "MAE_common": float(cm_test.loc[nm, "MAE_common"]),
            "RMSE_common": float(cm_test.loc[nm, "RMSE_common"]),
            "MAE_diff_vs_recommended_common": diff_m,
            "diff_CI95_low": d_lo,
            "diff_CI95_high": d_hi,
            "offline_similarity_pairs": off_p,
            "online_similarity_computations_30_targets": on_c,
            "online_sim_seconds_30_targets": s_on,
            "online_pred_seconds_30_targets": p_on,
            "measured_online_seconds_30_targets": t_on,
            "offline_all_pairs_cpu_seconds": off_s,
            "estimated_dense_memory_MB": mem_mb,
            "estimated_dense_memory_GB": mem_mb / 1e3,
            "principal_limitations": lim,
            "recommended": bool(nm == recommended_config),
        })

    r9_df = pd.DataFrame(r9_rows)
    S.write_csv(r9_df, S.FINAL_FOLDER / "R9_final_comparison_test.csv")
    S.write_csv(r9_df, S.FINAL_FOLDER / "R10_decision_matrix.csv")

    # Fig 23: Final comparison (left: Test MAE + 95% CI + common MAE; right: Coverage vs Online Computations)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.1))
    short_lbls = ["Global UB", "Global IB", "Strict Cluster", "Relaxed Cluster"]
    xi = np.arange(len(r9_df))
    y_mae = r9_df["MAE"].to_numpy()
    yerr = np.vstack([y_mae - r9_df["MAE_CI95_low"].to_numpy(), r9_df["MAE_CI95_high"].to_numpy() - y_mae])
    bar_cols = ["#2f855a" if rec else "#3182ce" for rec in r9_df["recommended"]]
    axes[0].bar(xi, y_mae, yerr=yerr, capsize=4, color=bar_cols, alpha=0.85, width=0.52, label="Test MAE (95% bootstrap CI)")
    axes[0].scatter(xi, r9_df["MAE_common"], color="black", marker="^", s=46, zorder=5,
                    label=f"MAE on {int(r9_df['n_common_pairs'].iloc[0])} common pairs")
    axes[0].set_xticks(xi, short_lbls)
    axes[0].set_ylim(0, max(r9_df["MAE_CI95_high"]) * 1.22)
    axes[0].set(title="Final Test MAE & 95% Bootstrap CIs", ylabel="MAE")
    axes[0].legend(fontsize=8)

    sc_pts = axes[1].scatter(
        r9_df["online_similarity_computations_30_targets"],
        r9_df["coverage_pct"],
        c=r9_df["MAE"],
        cmap="RdYlGn_r",
        s=155,
        edgecolor="black",
        zorder=4,
    )
    fig.colorbar(sc_pts, ax=axes[1], label="Test MAE")
    offsets = [(6, 5), (-48, -14), (6, 5), (6, -12)]
    for sl, (_, rr), off in zip(short_lbls, r9_df.iterrows(), offsets):
        axes[1].annotate(sl, (rr["online_similarity_computations_30_targets"], rr["coverage_pct"]),
                         xytext=off, textcoords="offset points", fontsize=8.5, fontweight="bold")
    axes[1].set_xscale("log")
    axes[1].set(title="Coverage vs. Online Similarity Computations",
                xlabel="Online Similarity Computations (30 targets, log scale)",
                ylabel="Prediction Coverage (%)")
    S.export_plot(fig, S.FINAL_FOLDER / "fig23_final_comparison.png")

    rec_te = r9_df[r9_df["recommended"]].iloc[0]
    cheap_te = r9_df.sort_values("online_similarity_computations_30_targets").iloc[0]

    r10_doc = {
        "recommended_configuration": recommended_config,
        "selection_rule": "Validation only: retain models within 5 percentage points of maximum coverage and within 0.01 MAE of the lowest eligible MAE; minimize on-demand online similarity comparisons, breaking ties by higher coverage then lower MAE. Practical tolerance is an engineering choice, not a statistical equivalence test.",
        "selection_rule_revision": "The practical MAE tolerance and cost tie-break were introduced during report review; this is a retrospective engineering sensitivity rule, not a preregistered rule.",
        "practical_MAE_tolerance": PRACTICAL_MAE_TOLERANCE,
        "validation_MAE_ceiling": float(val_mae_ceiling),
        "validation_coverage_floor": float(val_cov_floor),
        "validation_metrics": r9_val.to_dict(orient="records"),
        "recommended_test_summary": rec_te.to_dict(),
        "cheapest_online_vs_recommended": {
            "cheapest_online_config": str(cheap_te["config"]),
            "cheapest_online_comparisons": int(cheap_te["online_similarity_computations_30_targets"]),
            "cheapest_coverage_pct": float(cheap_te["coverage_pct"]),
            "cheapest_MAE": float(cheap_te["MAE"]),
            "cheapest_MAE_common": float(cheap_te["MAE_common"]),
            "recommended_coverage_pct": float(rec_te["coverage_pct"]),
            "recommended_MAE": float(rec_te["MAE"]),
            "recommended_MAE_common": float(rec_te["MAE_common"]),
        },
    }
    S.write_json(r10_doc, S.FINAL_FOLDER / "R10_final_recommendation.json")

    # Write complete confidence record (Spec Section 1.3)
    prep = S.read_json(S.PREP_SUMMARY_JSON)
    checksum_targets = {
        "ratings.dat": S.RAW_RATINGS_DAT,
        "movies.dat": S.RAW_MOVIES_DAT,
        "users.dat": S.RAW_USERS_DAT,
        "ratings_clean.csv.gz": S.CLEAN_RATINGS_GZ,
        "duplicate_audit.csv": S.SPLITS_FOLDER / "duplicate_audit.csv",
        "train.csv.gz": S.SPLITS_FOLDER / "train.csv.gz",
        "test.csv.gz": S.SPLITS_FOLDER / "test.csv.gz",
        "subtrain.csv.gz": S.SPLITS_FOLDER / "subtrain.csv.gz",
        "valid.csv.gz": S.SPLITS_FOLDER / "valid.csv.gz",
        "target_users.csv": S.SPLITS_FOLDER / "target_users.csv",
    }
    confidence_record = {
        "seed": S.RANDOM_SEED,
        "bootstrap_resamples": BOOTSTRAP_DRAWS,
        "dataset": "MovieLens 1M",
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
            "platform": platform.platform(),
        },
        "data_checksums_md5": {k: _md5_of(p) for k, p in checksum_targets.items()},
        "dataset_profile": prep["matrix"],
        "split_sizes": prep["splits"],
        "selected_parameters": {
            "user_based": best_ub,
            "item_based": best_ib,
            "section3_mc": mc_cfg,
            "selected_K": K_sel,
            "boundary_relaxation": {"L": L_sel, "R": R_sel},
        },
        "recommended_configuration": recommended_config,
        "final_test_results_with_95pct_CI": r9_df.to_dict(orient="records"),
    }
    S.write_json(confidence_record, S.RESULTS_FOLDER / "confidence_record.json")
    print(f"FINAL RECOMMENDED CONFIGURATION: {recommended_config}")
    print(r9_df[["config", "coverage_pct", "MAE", "RMSE", "MAE_common", "online_similarity_computations_30_targets"]].to_string(index=False))


if __name__ == "__main__":
    main()
