"""
AIE425 Intelligent Recommender Systems - Fall 2026/2027
Assignment 1: Neighborhood and Clustering-Based Collaborative Filtering
Group 21 Members:
  - Mahmoud Adel (223105471) - Team Leader - Track A
  - Esmail hamed (223105568) - Track B
  - Mohamed Adel (223105470) - Track C (Lead: Section 2 Part 1)
Module: section2_neighborhood_cf/significance_weighting/cs2_user_discounting.py

Implements Section TWO Part 1 Case Study 2: The Discount Factor (Tasks 1-9 & Q2.4-Q2.7)
across beta in {none, 5, 10, 20, 40} for RC, MC, and PC on validation and test splits.
Outputs: results/section2/significance_weighting/user/* and results/final/R4_significance_weighting.csv
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utils import settings as S
from utils.sparse_matrix import build_split_matrix, read_target_users, read_movies_catalog
from utils.cf_math import (
    compute_user_similarities,
    apply_discount,
    select_topk_neighbors,
    predict_ub_pairs,
    score_predictions,
    score_common_subset,
    pick_validation_winner,
)

OUT_DIR = S.SEC2_FOLDER / "significance_weighting" / "user"
BETA_LIST = ["none"] + [str(b) for b in S.BETA_CANDIDATES]


def main():
    S.section_header("SECTION 2 - PART 1 - CS2: User-Based Significance Weighting (beta grid)")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    targets = read_target_users()
    t_uids = targets["user_id"].to_numpy(dtype=np.int32)
    movies = read_movies_catalog()
    title_map = dict(zip(movies["item_id"].astype(int), movies["title"].astype(str)))

    stages = {
        "valid": (build_split_matrix("subtrain"), pd.read_csv(S.SPLITS_FOLDER / "target_valid_pairs.csv")),
        "test": (build_split_matrix("train"), pd.read_csv(S.SPLITS_FOLDER / "target_test_pairs.csv")),
    }

    grid_rows = []
    preds_test = {}
    top10_test_records = []

    for stage_name, (srm, pairs_df) in stages.items():
        t_rows = np.array([srm.u_to_row[int(u)] for u in t_uids], dtype=np.int32)
        row_to_pos = {int(r): i for i, r in enumerate(t_rows)}
        sims = compute_user_similarities(srm, t_rows, measures=("RC", "MC", "PC"))
        ov = sims["n"]

        for m in S.UB_MEASURES:
            base_lists = {
                int(r): select_topk_neighbors(sims[m][pos], ov[pos], S.DEFAULT_TOPK)
                for pos, r in enumerate(t_rows)
            }
            for b_str in BETA_LIST:
                ds_mat = apply_discount(sims[m], ov, None if b_str == "none" else int(b_str))
                cur_lists = {}
                rep_pcts = []
                mean_ovs = []
                for pos, (uid, u_row) in enumerate(zip(t_uids, t_rows)):
                    nl = select_topk_neighbors(ds_mat[pos], ov[pos], S.DEFAULT_TOPK)
                    cur_lists[int(u_row)] = nl
                    b_set = set(base_lists[int(u_row)].tolist())
                    c_set = set(nl.tolist())
                    rep_pcts.append(0.0 if b_str == "none" or not b_set else 100.0 * len(b_set - c_set) / len(b_set))
                    if nl.size > 0:
                        mean_ovs.append(float(ov[pos, nl].mean()))
                    if stage_name == "test":
                        for rnk, v_row in enumerate(nl, 1):
                            top10_test_records.append({
                                "method": m,
                                "beta": b_str,
                                "target_user": int(uid),
                                "rank": rnk,
                                "neighbor_user": int(srm.user_ids[v_row]),
                                "discounted_sim": float(ds_mat[pos, v_row]),
                                "raw_sim": float(sims[m][pos, v_row]),
                                "n_corated": int(ov[pos, v_row]),
                            })

                pr = predict_ub_pairs(
                    srm, pairs_df, row_to_pos, ds_mat, ov, m, k=S.DEFAULT_TOPK,
                    pc_mean_v=sims.get("PC_mean_v"), neighbor_lists=cur_lists
                )
                if stage_name == "test":
                    preds_test[(m, b_str)] = pr
                sc = score_predictions(pr)
                grid_rows.append({
                    "stage": stage_name,
                    "method": m,
                    "beta": b_str,
                    "k": S.DEFAULT_TOPK,
                    **sc,
                    "pct_neighbors_replaced": float(np.mean(rep_pcts)),
                    "mean_neighbor_overlap": float(np.mean(mean_ovs)) if mean_ovs else 0.0,
                    "mean_contributors": float(pr.loc[pr["pred"].notna(), "n_contrib"].mean()) if sc["n_predicted"] > 0 else 0.0,
                })

    grid_df = pd.DataFrame(grid_rows)
    S.write_csv(grid_df, OUT_DIR / "user_discount_results.csv")
    S.write_csv(grid_df, S.FINAL_FOLDER / "R4_significance_weighting.csv")
    S.write_csv(pd.DataFrame(top10_test_records), OUT_DIR / "top10_neighbors_by_beta_test.csv")

    # Within-measure common-pair comparison on test across all 5 beta settings
    within_rows = []
    for m in S.UB_MEASURES:
        pm = {f"{m}_beta_{b}": preds_test[(m, b)] for b in BETA_LIST}
        cm = score_common_subset(pm)
        cm["method"] = m
        cm["beta"] = BETA_LIST
        within_rows.append(cm)
    within_df = pd.concat(within_rows, ignore_index=True)
    S.write_csv(within_df, OUT_DIR / "test_common_pairs_within_measure.csv")

    # Task 7: Select best beta per measure on validation
    selected_betas = {}
    for m in S.UB_MEASURES:
        v_sub = grid_df[(grid_df["stage"] == "valid") & (grid_df["method"] == m)]
        win, floor = pick_validation_winner(v_sub)
        t_match = grid_df[(grid_df["stage"] == "test") & (grid_df["method"] == m) & (grid_df["beta"] == win["beta"])].iloc[0]
        selected_betas[m] = {
            "beta": str(win["beta"]),
            "valid_MAE": float(win["MAE"]),
            "valid_RMSE": float(win["RMSE"]),
            "valid_coverage_pct": float(win["coverage_pct"]),
            "valid_coverage_floor": float(floor),
            "test_MAE": float(t_match["MAE"]),
            "test_RMSE": float(t_match["RMSE"]),
            "test_coverage_pct": float(t_match["coverage_pct"]),
            "test_pct_replaced": float(t_match["pct_neighbors_replaced"]),
        }
    S.write_json(selected_betas, OUT_DIR / "selected_betas_user.json")

    # Plot Fig 9: MAE, Coverage, and % Replaced vs beta on test
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.7))
    colors_m = {"RC": "#3182ce", "MC": "#dd6b20", "PC": "#2f855a"}
    for m in S.UB_MEASURES:
        st = grid_df[(grid_df["stage"] == "test") & (grid_df["method"] == m)].reset_index(drop=True)
        xs = np.arange(len(BETA_LIST))
        axes[0].plot(xs, st["MAE"], "o-", color=colors_m[m], label=m)
        axes[1].plot(xs, st["coverage_pct"], "s-", color=colors_m[m], label=m)
        axes[2].plot(xs, st["pct_neighbors_replaced"], "^-", color=colors_m[m], label=m)
    for ax in axes:
        ax.set_xticks(np.arange(len(BETA_LIST)), BETA_LIST)
        ax.set_xlabel("Discount Threshold beta")
        ax.legend(fontsize=8)
    axes[0].set(title="Test MAE vs. beta (k = 10)", ylabel="MAE")
    axes[1].set(title="Test Coverage vs. beta (k = 10)", ylabel="Coverage (%)")
    axes[2].set(title="Top-10 Neighbors Replaced (%)", ylabel="Replaced (%)")
    S.export_plot(fig, OUT_DIR / "fig09_user_discounting.png")

    # Task 8: >= 2 improved and >= 2 worsened test prediction examples under MC at selected beta
    b_mc = selected_betas["MC"]["beta"]
    b_eff = b_mc if b_mc != "none" else "40"
    m_ex = preds_test[("MC", "none")].merge(
        preds_test[("MC", b_eff)], on=["user_id", "item_id", "rating"], suffixes=("_before", "_after")
    ).dropna(subset=["pred_before", "pred_after"]).copy()
    m_ex["err_before"] = (m_ex["rating"] - m_ex["pred_before"]).abs()
    m_ex["err_after"] = (m_ex["rating"] - m_ex["pred_after"]).abs()
    m_ex["err_change"] = m_ex["err_after"] - m_ex["err_before"]
    m_ex["title"] = m_ex["item_id"].map(title_map)

    improved_ex = m_ex.sort_values("err_change", ascending=True, kind="stable").head(3).assign(outcome="improved")
    worsened_ex = m_ex.sort_values("err_change", ascending=False, kind="stable").head(3).assign(outcome="worsened")
    ex_df = pd.concat([improved_ex, worsened_ex], ignore_index=True)
    S.write_csv(ex_df, OUT_DIR / "discount_prediction_examples.csv")

    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    labels_ex = [f"U{int(r.user_id)}/M{int(r.item_id)}\n({r.outcome[:3]}.)" for _, r in ex_df.iterrows()]
    xi = np.arange(len(ex_df))
    ax.bar(xi - 0.18, ex_df["err_before"], width=0.34, label="Before discount (beta=none)", color="#a0aec0")
    ax.bar(xi + 0.18, ex_df["err_after"], width=0.34, label=f"After discount (beta={b_eff})", color="#2b6cb0")
    ax.set_xticks(xi, labels_ex, fontsize=8)
    ax.set(title=f"Concrete Predictions Improved vs. Worsened by Discounting (MC, beta={b_eff})",
           ylabel="Absolute Prediction Error |r - r_hat|")
    ax.legend(fontsize=8)
    S.export_plot(fig, OUT_DIR / "fig10_discount_examples.png")

    # Task 9: Negative & undefined similarities analysis on test split (explicitly excluding self-pairs)
    srm_tr, _ = stages["test"]
    t_rows_tr = np.array([srm_tr.u_to_row[int(u)] for u in t_uids], dtype=np.int32)
    sims_tr = compute_user_similarities(srm_tr, t_rows_tr, measures=("RC", "MC", "PC"))
    ov_tr = sims_tr["n"]
    self_mask = t_rows_tr[:, None] == np.arange(srm_tr.m)[None, :]

    neg_rows = []
    for m in S.UB_MEASURES:
        sm = sims_tr[m]
        defined = (~np.isnan(sm)) & (~self_mask)
        undef_ge2 = int(((ov_tr >= S.MIN_OVERLAP) & (~defined) & (~self_mask)).sum())
        undef_lt2 = int(((ov_tr < S.MIN_OVERLAP) & (~self_mask)).sum())
        neg_mask = defined & (sm < 0.0)
        n_def = int(defined.sum())
        n_neg = int(neg_mask.sum())
        ds20 = apply_discount(sm, ov_tr, 20)
        ds40 = apply_discount(sm, ov_tr, 40)
        neg_rows.append({
            "method": m,
            "defined_pairs": n_def,
            "negative_pairs": n_neg,
            "pct_negative_of_defined": float(100.0 * n_neg / max(n_def, 1)),
            "mean_neg_before": float(sm[neg_mask].mean()) if n_neg > 0 else np.nan,
            "mean_neg_beta20": float(ds20[neg_mask].mean()) if n_neg > 0 else np.nan,
            "mean_neg_beta40": float(ds40[neg_mask].mean()) if n_neg > 0 else np.nan,
            "undefined_overlap_lt2": undef_lt2,
            "undefined_zero_denom_ge2": undef_ge2,
        })
    neg_df = pd.DataFrame(neg_rows)
    S.write_csv(neg_df, OUT_DIR / "negative_and_undefined_similarities.csv")

    # Q2.7 empirical pair where neighbor B (lower original MC, larger overlap) overtakes neighbor A after discounting
    pos0 = 0
    s0_mc = sims_tr["MC"][pos0]
    ov0 = ov_tr[pos0]
    ds0_40 = apply_discount(s0_mc, ov0, 40)
    top_before = select_topk_neighbors(s0_mc, ov0, 1)[0]
    top_after = select_topk_neighbors(ds0_40, ov0, 1)[0]
    q27_demo = {
        "target_user": int(t_uids[pos0]),
        "neighbor_low_overlap": int(srm_tr.user_ids[top_before]),
        "sim_before_low": float(s0_mc[top_before]),
        "n_low": int(ov0[top_before]),
        "ds40_low": float(ds0_40[top_before]),
        "neighbor_high_overlap": int(srm_tr.user_ids[top_after]),
        "sim_before_high": float(s0_mc[top_after]),
        "n_high": int(ov0[top_after]),
        "ds40_high": float(ds0_40[top_after]),
    }

    S.write_json({
        "selected_betas": selected_betas,
        "negative_and_undefined": neg_rows,
        "q27_empirical_overtake": q27_demo,
    }, OUT_DIR / "cs2_user_summary.json")
    print("Selected user-based betas (validation):", {k: v["beta"] for k, v in selected_betas.items()})


if __name__ == "__main__":
    main()
