"""
AIE425 Intelligent Recommender Systems - Fall 2026/2027
Assignment 1: Neighborhood and Clustering-Based Collaborative Filtering
Group 21 Members:
  - Mahmoud Adel (223105471) - Team Leader - Track A
  - Esmail hamed (223105568) - Track B
  - Mohamed Adel (223105470) - Track C
Module: section2_neighborhood_cf/section2_consolidated.py (Track D - Whole Group)

Prepares the Section TWO consolidated comparison across Raw Cosine, Mean-Centered Cosine,
Pearson Correlation, and Item-Based Adjusted Cosine (with and without discounting),
recording neighbor replacement, subtrain-vs-train neighbor stability, prediction errors,
own-subset and common-pair accuracy, coverage, computational cost, strongest failure cases,
and an evidence-based Section 2 recommendation.
Outputs: results/section2/consolidated/*
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import settings as S
from utils.sparse_matrix import build_split_matrix, read_target_users, read_movies_catalog
from utils.cf_math import (
    compute_user_similarities,
    compute_item_adjusted_cosine,
    apply_discount,
    select_topk_neighbors,
    predict_ub_pairs,
    predict_ib_pairs,
    score_predictions,
    score_common_subset,
)

OUT_DIR = S.SEC2_FOLDER / "consolidated"
BETA_LIST = ["none"] + [str(b) for b in S.BETA_CANDIDATES]


def main():
    S.section_header("SECTION 2 DELIVERABLE: Consolidated Neighborhood CF Comparison")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    srm_tr = build_split_matrix("train")
    srm_sub = build_split_matrix("subtrain")
    targets = read_target_users()
    test_pairs = pd.read_csv(S.SPLITS_FOLDER / "target_test_pairs.csv")
    movies = read_movies_catalog()
    title_map = dict(zip(movies["item_id"].astype(int), movies["title"].astype(str)))

    sel_betas_u = S.read_json(S.SEC2_FOLDER / "significance_weighting" / "user" / "selected_betas_user.json")
    best_ub = S.read_json(S.SEC2_FOLDER / "best_user_config.json")
    best_ib = S.read_json(S.SEC2_FOLDER / "best_item_config.json")

    t_uids = targets["user_id"].to_numpy(dtype=np.int32)
    t_rows = np.array([srm_tr.u_to_row[int(u)] for u in t_uids], dtype=np.int32)
    row_to_pos = {int(r): i for i, r in enumerate(t_rows)}

    sim_times_ub = {}
    sims_tr = {}
    sims_sub = {}
    for m in S.UB_MEASURES:
        with S.StageWatch() as sw_m:
            res_m = compute_user_similarities(srm_tr, t_rows, measures=(m,))
        sim_times_ub[m] = sw_m.wall
        sims_tr[m] = res_m
        sims_sub[m] = compute_user_similarities(srm_sub, t_rows, measures=(m,))

    req_item_ids = np.sort(test_pairs["item_id"].unique())
    req_cols = np.array([srm_tr.i_to_col[int(i)] for i in req_item_ids if int(i) in srm_tr.i_to_col], dtype=np.int32)
    col_to_pos = {int(c): p for p, c in enumerate(req_cols)}

    with S.StageWatch() as sw_ib:
        ib_tr = compute_item_adjusted_cosine(srm_tr, req_cols)
    ib_sim_sec = sw_ib.wall
    ib_sub = compute_item_adjusted_cosine(srm_sub, req_cols)

    rows = []
    pred_all = {}
    pred_selected = {}

    # 1. Beta grid at k = 10 for UB-RC, UB-MC, UB-PC
    for m in S.UB_MEASURES:
        ov_t = sims_tr[m]["n"]
        ov_s = sims_sub[m]["n"]
        base_10 = {pos: set(select_topk_neighbors(sims_tr[m][m][pos], ov_t[pos], 10).tolist()) for pos in range(len(t_rows))}
        for b_str in BETA_LIST:
            b_val = None if b_str == "none" else int(b_str)
            ds_t = apply_discount(sims_tr[m][m], ov_t, b_val)
            ds_s = apply_discount(sims_sub[m][m], ov_s, b_val)
            nl_map = {}
            reps, stabs = [], []
            for pos, u_row in enumerate(t_rows):
                lt = select_topk_neighbors(ds_t[pos], ov_t[pos], 10)
                ls = select_topk_neighbors(ds_s[pos], ov_s[pos], 10)
                nl_map[int(u_row)] = lt
                st_set = set(lt.tolist())
                if base_10[pos]:
                    reps.append(0.0 if b_str == "none" else 100.0 * len(base_10[pos] - st_set) / len(base_10[pos]))
                if st_set:
                    stabs.append(100.0 * len(st_set & set(ls.tolist())) / len(st_set))
            cfg_lbl = f"UB-{m} beta={b_str} k=10"
            with S.StageWatch() as sw_p:
                pr = predict_ub_pairs(srm_tr, test_pairs, row_to_pos, ds_t, ov_t, m, k=10,
                                      pc_mean_v=sims_tr[m].get("PC_mean_v"), neighbor_lists=nl_map)
            pred_all[cfg_lbl] = pr
            rows.append({
                "family": "user-based",
                "measure": m,
                "beta": b_str,
                "k": 10,
                **score_predictions(pr, cfg_lbl),
                "pct_topk_replaced_by_discount": float(np.mean(reps)) if reps else 0.0,
                "topk_split_stability_pct": float(np.mean(stabs)) if stabs else 0.0,
                "similarity_computations": int(len(t_rows) * (srm_tr.m - 1)),
                "similarity_seconds": sim_times_ub[m],
                "prediction_seconds": sw_p.wall,
            })

    # 2. Beta grid at k = 10 for IB-ACOS
    base_ib10 = {p: set(select_topk_neighbors(ib_tr["ACOS"][p], ib_tr["n"][p], 10).tolist()) for p in range(len(req_cols))}
    for b_str in BETA_LIST:
        b_val = None if b_str == "none" else int(b_str)
        ds_t = apply_discount(ib_tr["ACOS"], ib_tr["n"], b_val)
        ds_s = apply_discount(ib_sub["ACOS"], ib_sub["n"], b_val)
        il_map = {}
        reps, stabs = [], []
        for p, c in enumerate(req_cols):
            lt = select_topk_neighbors(ds_t[p], ib_tr["n"][p], 10)
            ls = select_topk_neighbors(ds_s[p], ib_sub["n"][p], 10)
            il_map[int(c)] = lt
            st_set = set(lt.tolist())
            if base_ib10[p]:
                reps.append(0.0 if b_str == "none" else 100.0 * len(base_ib10[p] - st_set) / len(base_ib10[p]))
            if st_set:
                stabs.append(100.0 * len(st_set & set(ls.tolist())) / len(st_set))
        cfg_lbl = f"IB-ACOS beta={b_str} k=10"
        with S.StageWatch() as sw_p:
            pr = predict_ib_pairs(srm_tr, test_pairs, col_to_pos, ds_t, ib_tr["n"], k=10, item_Lists=il_map)
        pred_all[cfg_lbl] = pr
        rows.append({
            "family": "item-based",
            "measure": "ACOS",
            "beta": b_str,
            "k": 10,
            **score_predictions(pr, cfg_lbl),
            "pct_topk_replaced_by_discount": float(np.mean(reps)) if reps else 0.0,
            "topk_split_stability_pct": float(np.mean(stabs)) if stabs else 0.0,
            "similarity_computations": int(len(req_cols) * (srm_tr.n - 1)),
            "similarity_seconds": ib_sim_sec,
            "prediction_seconds": sw_p.wall,
        })

    # 3. Four selected best-(beta, k) winners (UB-RC, UB-MC, UB-PC, IB-ACOS)
    for m in S.UB_MEASURES:
        b_sel = sel_betas_u[m]["beta"]
        k_sel = int(best_ub["best_k_per_method"][m])
        ov_t, ov_s = sims_tr[m]["n"], sims_sub[m]["n"]
        ds_t = apply_discount(sims_tr[m][m], ov_t, None if b_sel == "none" else int(b_sel))
        ds_s = apply_discount(sims_sub[m][m], ov_s, None if b_sel == "none" else int(b_sel))
        nl_map, reps, stabs = {}, [], []
        for pos, u_row in enumerate(t_rows):
            bk = set(select_topk_neighbors(sims_tr[m][m][pos], ov_t[pos], k_sel).tolist())
            lt = select_topk_neighbors(ds_t[pos], ov_t[pos], k_sel)
            ls = select_topk_neighbors(ds_s[pos], ov_s[pos], k_sel)
            nl_map[int(u_row)] = lt
            st_set = set(lt.tolist())
            if bk:
                reps.append(0.0 if b_sel == "none" else 100.0 * len(bk - st_set) / len(bk))
            if st_set:
                stabs.append(100.0 * len(st_set & set(ls.tolist())) / len(st_set))
        cfg_lbl = f"UB-{m} beta={b_sel} k={k_sel} (selected)"
        with S.StageWatch() as sw_p:
            pr = predict_ub_pairs(srm_tr, test_pairs, row_to_pos, ds_t, ov_t, m, k=k_sel,
                                  pc_mean_v=sims_tr[m].get("PC_mean_v"), neighbor_lists=nl_map)
        pred_all[cfg_lbl] = pred_selected[cfg_lbl] = pr
        rows.append({
            "family": "user-based",
            "measure": m,
            "beta": b_sel,
            "k": k_sel,
            **score_predictions(pr, cfg_lbl),
            "pct_topk_replaced_by_discount": float(np.mean(reps)) if reps else 0.0,
            "topk_split_stability_pct": float(np.mean(stabs)) if stabs else 0.0,
            "similarity_computations": int(len(t_rows) * (srm_tr.m - 1)),
            "similarity_seconds": sim_times_ub[m],
            "prediction_seconds": sw_p.wall,
        })

    b_ib, k_ib = best_ib["beta"], int(best_ib["k"])
    ds_it = apply_discount(ib_tr["ACOS"], ib_tr["n"], None if b_ib == "none" else int(b_ib))
    ds_is = apply_discount(ib_sub["ACOS"], ib_sub["n"], None if b_ib == "none" else int(b_ib))
    il_map, reps_i, stabs_i = {}, [], []
    for p, c in enumerate(req_cols):
        bk = set(select_topk_neighbors(ib_tr["ACOS"][p], ib_tr["n"][p], k_ib).tolist())
        lt = select_topk_neighbors(ds_it[p], ib_tr["n"][p], k_ib)
        ls = select_topk_neighbors(ds_is[p], ib_sub["n"][p], k_ib)
        il_map[int(c)] = lt
        st_set = set(lt.tolist())
        if bk:
            reps_i.append(0.0 if b_ib == "none" else 100.0 * len(bk - st_set) / len(bk))
        if st_set:
            stabs_i.append(100.0 * len(st_set & set(ls.tolist())) / len(st_set))
    cfg_ib_sel = f"IB-ACOS beta={b_ib} k={k_ib} (selected)"
    with S.StageWatch() as sw_p:
        pr_ib = predict_ib_pairs(srm_tr, test_pairs, col_to_pos, ds_it, ib_tr["n"], k=k_ib, item_Lists=il_map)
    pred_all[cfg_ib_sel] = pred_selected[cfg_ib_sel] = pr_ib
    rows.append({
        "family": "item-based",
        "measure": "ACOS",
        "beta": b_ib,
        "k": k_ib,
        **score_predictions(pr_ib, cfg_ib_sel),
        "pct_topk_replaced_by_discount": float(np.mean(reps_i)) if reps_i else 0.0,
        "topk_split_stability_pct": float(np.mean(stabs_i)) if stabs_i else 0.0,
        "similarity_computations": int(len(req_cols) * (srm_tr.n - 1)),
        "similarity_seconds": ib_sim_sec,
        "prediction_seconds": sw_p.wall,
    })

    cons_df = pd.DataFrame(rows)
    within_list = []
    for meas in S.UB_MEASURES + ["ACOS"]:
        grp = {k_: v_ for k_, v_ in pred_all.items() if f"-{meas} " in k_ and "(selected)" not in k_}
        within_list.append(score_common_subset(grp).rename(columns={
            "n_common_pairs": "n_common_within_measure",
            "MAE_common": "MAE_common_within_measure",
            "RMSE_common": "RMSE_common_within_measure",
        }))
    cm_within = pd.concat(within_list, ignore_index=True)
    cm_sel = score_common_subset(pred_selected).rename(columns={
        "n_common_pairs": "n_common_selected",
        "MAE_common": "MAE_common_selected",
        "RMSE_common": "RMSE_common_selected",
    })
    cons_df = cons_df.merge(cm_within, on="config", how="left").merge(cm_sel, on="config", how="left")
    S.write_csv(cons_df, OUT_DIR / "section2_consolidated_comparison.csv")

    # Strongest failure cases & signed error by true rating across the 4 selected winners
    fail_rows = []
    ebt_rows = []
    for lbl, pr in pred_selected.items():
        done = pr.dropna(subset=["pred"]).copy()
        done["signed_error"] = done["pred"] - done["rating"]
        done["abs_error"] = done["signed_error"].abs()
        done["title"] = done["item_id"].map(title_map)
        for _, fr in done.nlargest(5, "abs_error").iterrows():
            fail_rows.append({"config": lbl, **fr.to_dict()})
        for tr_val, g_r in done.groupby("rating"):
            ebt_rows.append({
                "config": lbl,
                "true_rating": int(tr_val),
                "n_pairs": int(len(g_r)),
                "mean_signed_error": float(g_r["signed_error"].mean()),
                "MAE": float(g_r["abs_error"].mean()),
            })
    S.write_csv(pd.DataFrame(fail_rows), OUT_DIR / "strongest_failure_cases.csv")
    ebt_df = pd.DataFrame(ebt_rows)
    S.write_csv(ebt_df, OUT_DIR / "error_by_true_rating.csv")

    # Fig 15: Signed error by true rating
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for lbl, grp in ebt_df.groupby("config"):
        g_s = grp.sort_values("true_rating")
        ax.plot(g_s["true_rating"], g_s["mean_signed_error"], "o-", label=lbl.replace(" (selected)", ""))
    ax.axhline(0.0, color="black", ls="--", lw=1.0)
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set(title="Mean Signed Error (pred - true) by True Rating", xlabel="True Movie Rating", ylabel="Mean (pred - true)")
    ax.legend(fontsize=7.8)
    S.export_plot(fig, OUT_DIR / "fig15_error_by_true_rating.png")

    # Fig 16: Accuracy vs Coverage trade-off across all Section 2 configurations
    fig, ax = plt.subplots(figsize=(7.9, 4.5))
    m_colors = {"RC": "#3182ce", "MC": "#dd6b20", "PC": "#2f855a", "ACOS": "#805ad5"}
    callout_offsets = {"RC": (-92, -13), "PC": (-78, 34), "MC": (-118, -27), "ACOS": (-46, -30)}
    for meas in S.UB_MEASURES + ["ACOS"]:
        sub_g = cons_df[(cons_df["measure"] == meas) & (~cons_df["config"].str.contains("selected"))]
        ax.plot(sub_g["coverage_pct"], sub_g["MAE"], "o--", alpha=0.65, color=m_colors[meas], label=f"{meas} (k=10 beta sweep)")
        sub_s = cons_df[(cons_df["measure"] == meas) & (cons_df["config"].str.contains("selected"))]
        x_s, y_s = float(sub_s["coverage_pct"].iloc[0]), float(sub_s["MAE"].iloc[0])
        ax.scatter([x_s], [y_s], s=110, marker="*", color=m_colors[meas], edgecolor="black",
                   zorder=6, label=f"{meas} selected (beta={sub_s['beta'].iloc[0]}, k={int(sub_s['k'].iloc[0])})")
        dx, dy = callout_offsets[meas]
        ax.annotate(
            f"{meas} ({x_s:.1f}%, {y_s:.3f})",
            xy=(x_s, y_s),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.3,
            color=m_colors[meas],
            fontweight="bold",
            arrowprops={"arrowstyle": "->", "color": m_colors[meas], "lw": 0.8},
        )
    ax.set_xlim(0, 102)
    ax.set_ylim(0.71, 1.25)
    ax.set(title="Section 2 Accuracy vs. Coverage Trade-Off (Test Set)",
           xlabel="Prediction Coverage (%)", ylabel="Test MAE (lower is better)")
    ax.legend(fontsize=7.2, ncol=2, loc="upper right")
    S.export_plot(fig, OUT_DIR / "fig16_section2_accuracy_vs_coverage.png")

    # Determine overall Section 2 winner strictly from validation metrics of best_ub vs best_ib
    v_max_cov = max(best_ub["valid_coverage_pct"], best_ib["valid_coverage_pct"])
    v_floor = v_max_cov - 5.0
    cands_s2 = []
    if best_ub["valid_coverage_pct"] >= v_floor - 1e-9:
        cands_s2.append(("user-based", best_ub))
    if best_ib["valid_coverage_pct"] >= v_floor - 1e-9:
        cands_s2.append(("item-based", best_ib))
    cands_s2.sort(key=lambda pair: pair[1]["valid_MAE"])
    win_family, win_cfg = cands_s2[0]

    S.write_json({
        "n_requested_test_items": int(len(req_cols)),
        "best_user_based": best_ub,
        "best_item_based": best_ib,
        "overall_section2_winner_family": win_family,
        "overall_section2_winner": win_cfg,
    }, OUT_DIR / "section2_recommendation.json")
    print(f"Section 2 overall winner (validation rule): {win_family} -> {win_cfg['method']} beta={win_cfg['beta']} k={win_cfg['k']}")


if __name__ == "__main__":
    main()
