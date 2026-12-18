"""
AIE425 Intelligent Recommender Systems - Fall 2026/2027
Assignment 1: Neighborhood and Clustering-Based Collaborative Filtering
Group 21 Members:
  - Mahmoud Adel (223105471) - Team Leader - Track A
  - Esmail hamed (223105568) - Track B
  - Mohamed Adel (223105470) - Track C (Lead: Section 2 Part 1)
Module: section2_neighborhood_cf/user_based/cs3_neighborhood_k.py

Implements Section TWO Part 1 Case Study 3: Neighborhood Size Versus Prediction Quality
(Tasks 1-5 & Q2.8) across k in {5, 10, 20, 40} for the best-beta user-based configurations.
Outputs: results/section2/user_based/cs3/* and results/section2/best_user_config.json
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
    compute_user_similarities,
    apply_discount,
    predict_ub_pairs,
    score_predictions,
    score_common_subset,
    pick_validation_winner,
)

OUT_DIR = S.SEC2_FOLDER / "user_based" / "cs3"


def main():
    S.section_header("SECTION 2 - PART 1 - CS3: Neighborhood Size k in {5, 10, 20, 40}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    sel_betas = S.read_json(S.SEC2_FOLDER / "significance_weighting" / "user" / "selected_betas_user.json")
    targets = read_target_users()
    t_uids = targets["user_id"].to_numpy(dtype=np.int32)
    act_map = dict(zip(targets["user_id"].astype(int), targets["activity_group"].astype(str)))
    ntrain_map = dict(zip(targets["user_id"].astype(int), targets["n_train"].astype(int)))

    stages = {
        "valid": (build_split_matrix("subtrain"), pd.read_csv(S.SPLITS_FOLDER / "target_valid_pairs.csv")),
        "test": (build_split_matrix("train"), pd.read_csv(S.SPLITS_FOLDER / "target_test_pairs.csv")),
    }

    k_rows = []
    test_preds = {}
    sens_rows = []

    for stage_name, (srm, pairs_df) in stages.items():
        t_rows = np.array([srm.u_to_row[int(u)] for u in t_uids], dtype=np.int32)
        row_to_pos = {int(r): i for i, r in enumerate(t_rows)}
        sims = compute_user_similarities(srm, t_rows, measures=("RC", "MC", "PC"))
        ov = sims["n"]

        for m in S.UB_MEASURES:
            b_str = sel_betas[m]["beta"]
            ds_mat = apply_discount(sims[m], ov, None if b_str == "none" else int(b_str))
            for k in S.NEIGHBOR_K_GRID:
                pr = predict_ub_pairs(
                    srm, pairs_df, row_to_pos, ds_mat, ov, m, k=k, pc_mean_v=sims.get("PC_mean_v")
                )
                sc = score_predictions(pr)
                done = pr.dropna(subset=["pred"])
                k_rows.append({
                    "stage": stage_name,
                    "method": m,
                    "beta": b_str,
                    "k": int(k),
                    **sc,
                    "mean_contributors": float(done["n_contrib"].mean()) if len(done) else 0.0,
                    "median_contributors": float(done["n_contrib"].median()) if len(done) else 0.0,
                    "pct_single_contributor": float(100.0 * (done["n_contrib"] == 1).mean()) if len(done) else 0.0,
                })
                if stage_name == "test":
                    test_preds[(m, int(k))] = pr
                    # Also check item-specific peer mode at k for sensitivity check
                    pr_is = predict_ub_pairs(
                        srm, pairs_df, row_to_pos, ds_mat, ov, m, k=k,
                        pc_mean_v=sims.get("PC_mean_v"), peer_mode="item_specific"
                    )
                    sc_is = score_predictions(pr_is)
                    sens_rows.append({"method": m, "beta": b_str, "k": int(k), "peer_mode": "item_specific", **sc_is})

    k_df = pd.DataFrame(k_rows)
    S.write_csv(k_df, OUT_DIR / "k_sweep_results.csv")
    S.write_csv(pd.DataFrame(sens_rows), OUT_DIR / "item_specific_sensitivity_test.csv")

    # Task 5: Select overall best user-based configuration on validation
    valid_all = k_df[k_df["stage"] == "valid"].copy()
    win_ub, cov_floor = pick_validation_winner(valid_all)
    best_m = str(win_ub["method"])
    best_b = str(win_ub["beta"])
    best_k = int(win_ub["k"])
    test_win = k_df[(k_df["stage"] == "test") & (k_df["method"] == best_m) & (k_df["k"] == best_k)].iloc[0]

    best_k_by_m = {}
    for m in S.UB_MEASURES:
        wm, _ = pick_validation_winner(valid_all[valid_all["method"] == m])
        best_k_by_m[m] = int(wm["k"])

    best_ub_doc = {
        "method": best_m,
        "beta": best_b,
        "k": best_k,
        "valid_MAE": float(win_ub["MAE"]),
        "valid_RMSE": float(win_ub["RMSE"]),
        "valid_coverage_pct": float(win_ub["coverage_pct"]),
        "valid_coverage_floor": float(cov_floor),
        "test_MAE": float(test_win["MAE"]),
        "test_RMSE": float(test_win["RMSE"]),
        "test_coverage_pct": float(test_win["coverage_pct"]),
        "test_n_predicted": int(test_win["n_predicted"]),
        "best_k_per_method": best_k_by_m,
    }
    S.write_json(best_ub_doc, S.SEC2_FOLDER / "best_user_config.json")

    # Common-pair evaluation across k in {5, 10, 20, 40} for the winning measure
    cm_k = score_common_subset({f"k={k}": test_preds[(best_m, k)] for k in S.NEIGHBOR_K_GRID})
    S.write_csv(cm_k, OUT_DIR / "common_pairs_across_k_test.csv")

    # Task 3: Identify ALL users for whom increasing k from 5 to 40 worsens accuracy on common pairs
    p_k5 = test_preds[(best_m, 5)]
    p_k40 = test_preds[(best_m, 40)]
    merged_u = p_k5.merge(p_k40, on=["user_id", "item_id", "rating"], suffixes=("_k5", "_k40")).dropna(
        subset=["pred_k5", "pred_k40"]
    )
    user_k_rows = []
    for uid, grp in merged_u.groupby("user_id"):
        uid_i = int(uid)
        mae5 = float((grp["rating"] - grp["pred_k5"]).abs().mean())
        mae40 = float((grp["rating"] - grp["pred_k40"]).abs().mean())
        user_k_rows.append({
            "user_id": uid_i,
            "activity_group": act_map.get(uid_i, ""),
            "n_train": ntrain_map.get(uid_i, 0),
            "n_common_pairs": int(len(grp)),
            "MAE_k5": mae5,
            "MAE_k40": mae40,
            "delta_MAE_k40_minus_k5": mae40 - mae5,
            "mean_contrib_k5": float(grp["n_contrib_k5"].mean()),
            "mean_contrib_k40": float(grp["n_contrib_k40"].mean()),
        })
    pu_df = pd.DataFrame(user_k_rows).sort_values("delta_MAE_k40_minus_k5", ascending=False, kind="stable").reset_index(drop=True)
    S.write_csv(pu_df, OUT_DIR / "per_user_k5_vs_k40.csv")
    worse_df = pu_df[pu_df["delta_MAE_k40_minus_k5"] > 1e-9].copy().reset_index(drop=True)
    S.write_csv(worse_df, OUT_DIR / "users_worsened_at_k40.csv")

    # Plot Fig 11: MAE, Coverage, Mean Contributors vs k on test
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.7))
    colors_m = {"RC": "#3182ce", "MC": "#dd6b20", "PC": "#2f855a"}
    for m in S.UB_MEASURES:
        st = k_df[(k_df["stage"] == "test") & (k_df["method"] == m)].sort_values("k")
        lbl = f"{m} (beta={sel_betas[m]['beta']})"
        axes[0].plot(st["k"], st["MAE"], "o-", color=colors_m[m], label=lbl)
        axes[1].plot(st["k"], st["coverage_pct"], "s-", color=colors_m[m], label=lbl)
        axes[2].plot(st["k"], st["mean_contributors"], "^-", color=colors_m[m], label=lbl)
    for ax in axes:
        ax.set_xticks(S.NEIGHBOR_K_GRID)
        ax.set_xlabel("Neighborhood Size k")
        ax.legend(fontsize=8)
    axes[0].set(title="Test MAE vs. k", ylabel="MAE")
    axes[1].set(title="Test Coverage vs. k", ylabel="Coverage (%)")
    axes[2].set(title="Mean Contributing Raters per Prediction", ylabel="Contributors |S(u, i)|")
    S.export_plot(fig, OUT_DIR / "fig11_k_tradeoff.png")

    # Plot Fig 12: Per-user MAE at k=5 vs k=40
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    w_mask = pu_df["delta_MAE_k40_minus_k5"] > 1e-9
    ax.scatter(pu_df.loc[w_mask, "MAE_k5"], pu_df.loc[w_mask, "MAE_k40"], color="#c53030", s=38,
               label=f"Worsened at k=40 ({int(w_mask.sum())} users)")
    ax.scatter(pu_df.loc[~w_mask, "MAE_k5"], pu_df.loc[~w_mask, "MAE_k40"], color="#2b6cb0", s=38,
               label=f"Improved or equal at k=40 ({int((~w_mask).sum())} users)")
    lim_hi = float(max(pu_df["MAE_k5"].max(), pu_df["MAE_k40"].max()) * 1.1)
    ax.plot([0, lim_hi], [0, lim_hi], "--", color="black", lw=1.0, label="Parity line (y = x)")
    ax.set_xlim(0, lim_hi)
    ax.set_ylim(0, lim_hi)
    ax.set(title=f"Per-User Common-Pair MAE: k=5 vs. k=40 ({best_m}, beta={best_b})",
           xlabel="MAE at k = 5", ylabel="MAE at k = 40")
    ax.legend(fontsize=8, loc="upper left")
    S.export_plot(fig, OUT_DIR / "fig12_per_user_k5_vs_k40.png")

    S.write_json({
        "best_user_config": best_ub_doc,
        "common_pairs_across_k": cm_k.to_dict(orient="records"),
        "n_users_compared": int(len(pu_df)),
        "n_users_worsened_at_k40": int(len(worse_df)),
        "worse_users": worse_df.to_dict(orient="records"),
    }, OUT_DIR / "cs3_summary.json")
    print(f"Best user-based config: {best_m} beta={best_b} k={best_k} "
          f"(test MAE={best_ub_doc['test_MAE']:.3f}, cov={best_ub_doc['test_coverage_pct']:.1f}%) | "
          f"Users worse at k=40: {len(worse_df)}/{len(pu_df)}")


if __name__ == "__main__":
    main()
