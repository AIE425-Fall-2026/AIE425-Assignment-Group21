"""
AIE425 Intelligent Recommender Systems - Fall 2026/2027
Assignment 1: Neighborhood and Clustering-Based Collaborative Filtering
Group 21 Members:
  - Mahmoud Adel (223105471) - Team Leader - Track A
  - Esmail hamed (223105568) - Track B
  - Mohamed Adel (223105470) - Track C
Module: section2_neighborhood_cf/item_based/cs1_item_adjusted_cosine.py (Track D - Whole Group)

Implements Section TWO Part 2 Case Study 1: Adjusted Cosine and Item Relationships (Tasks 1-8).
Outputs: results/section2/item_based/cs1/* and results/final/R5_item_based_cf.csv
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
    compute_item_adjusted_cosine,
    apply_discount,
    select_topk_neighbors,
    predict_ub_pairs,
    predict_ib_pairs,
    score_predictions,
    score_common_subset,
)

OUT_DIR = S.SEC2_FOLDER / "item_based" / "cs1"
DISAGREEMENT_CUTOFF = 1.25


def main():
    S.section_header("SECTION 2 - PART 2 - CS1: Item-Based Adjusted Cosine & Disagreements")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    srm = build_split_matrix("train")
    targets = read_target_users()
    test_pairs = pd.read_csv(S.SPLITS_FOLDER / "target_test_pairs.csv")
    movies = read_movies_catalog()
    title_map = dict(zip(movies["item_id"].astype(int), movies["title"].astype(str)))

    # Task 2: Select 20 target items (10 frequent top-10%, 10 infrequent bottom-third with >= 5 ratings)
    rng = np.random.default_rng(S.RANDOM_SEED)
    counts = srm.item_counts
    q90 = float(np.quantile(counts, 0.90))
    q33 = float(np.quantile(counts, 1.0 / 3.0))

    freq_cols = np.where(counts >= q90)[0]
    infreq_cols = np.where((counts >= 5) & (counts <= max(q33, 15.0)))[0]
    chosen_freq = np.sort(rng.choice(freq_cols, size=10, replace=False))
    chosen_infreq = np.sort(rng.choice(infreq_cols, size=10, replace=False))
    target_20_cols = np.concatenate([chosen_freq, chosen_infreq])

    # Compute ACOS for union of 20 target items and all requested test items
    req_item_ids = np.sort(test_pairs["item_id"].unique())
    req_cols = np.array([srm.i_to_col[int(i)] for i in req_item_ids if int(i) in srm.i_to_col], dtype=np.int32)
    eval_cols = np.unique(np.concatenate([target_20_cols, req_cols]))
    col_to_pos = {int(c): p for p, c in enumerate(eval_cols)}

    with S.StageWatch() as sw_ib_sim:
        ib_res = compute_item_adjusted_cosine(srm, eval_cols)
    acos_mat = ib_res["ACOS"]
    ov_mat = ib_res["n"]

    # Tasks 3 & 4: Profile 20 target items & their top-10 similar items
    t20_rows = []
    top10_rows = []
    for grp_name, col_arr in (("frequent", chosen_freq), ("infrequent", chosen_infreq)):
        for c in col_arr:
            pos = col_to_pos[int(c)]
            iid = int(srm.item_ids[c])
            s_row = acos_mat[pos]
            n_row = ov_mat[pos]
            nbrs = select_topk_neighbors(s_row, n_row, S.DEFAULT_TOPK)
            t20_rows.append({
                "group": grp_name,
                "target_item": iid,
                "target_title": title_map.get(iid, f"Movie {iid}"),
                "n_train_ratings": int(counts[c]),
                "defined_candidate_items": int((~np.isnan(s_row)).sum()),
                "mean_top10_acos": float(s_row[nbrs].mean()) if nbrs.size else np.nan,
                "mean_top10_common_raters": float(n_row[nbrs].mean()) if nbrs.size else 0.0,
                "pct_top10_acos_ge_099": float(100.0 * (s_row[nbrs] >= 0.99).mean()) if nbrs.size else 0.0,
                "pct_top10_common_le_3": float(100.0 * (n_row[nbrs] <= 3).mean()) if nbrs.size else 0.0,
            })
            for rnk, jc in enumerate(nbrs, 1):
                jid = int(srm.item_ids[jc])
                top10_rows.append({
                    "group": grp_name,
                    "target_item": iid,
                    "rank": rnk,
                    "similar_item": jid,
                    "similar_title": title_map.get(jid, f"Movie {jid}"),
                    "adjusted_cosine": float(s_row[jc]),
                    "common_raters": int(n_row[jc]),
                })

    t20_df = pd.DataFrame(t20_rows)
    S.write_csv(t20_df, OUT_DIR / "target_20_items.csv")
    S.write_csv(pd.DataFrame(top10_rows), OUT_DIR / "target_20_top10_similar.csv")

    grp_prof = t20_df.groupby("group", as_index=False).agg(
        n_items=("target_item", "size"),
        mean_train_ratings=("n_train_ratings", "mean"),
        mean_defined_candidates=("defined_candidate_items", "mean"),
        mean_top10_acos=("mean_top10_acos", "mean"),
        mean_top10_common_raters=("mean_top10_common_raters", "mean"),
        pct_top10_acos_ge_099=("pct_top10_acos_ge_099", "mean"),
        pct_top10_common_le_3=("pct_top10_common_le_3", "mean"),
    )
    S.write_csv(grp_prof, OUT_DIR / "target_items_group_summary.csv")

    # Tasks 5 & 6: Predict test pairs with undiscounted IB (k=10) & compare against best UB from Part 1
    item_lists_k10 = {
        int(c): select_topk_neighbors(acos_mat[col_to_pos[int(c)]], ov_mat[col_to_pos[int(c)]], S.DEFAULT_TOPK)
        for c in req_cols
    }
    with S.StageWatch() as sw_ib_pred:
        pred_ib = predict_ib_pairs(srm, test_pairs, col_to_pos, acos_mat, ov_mat, k=S.DEFAULT_TOPK, item_Lists=item_lists_k10)
    S.write_csv(pred_ib, OUT_DIR / "predictions_test_ACOS_none_k10.csv")

    best_ub = S.read_json(S.SEC2_FOLDER / "best_user_config.json")
    t_uids = targets["user_id"].to_numpy(dtype=np.int32)
    t_rows = np.array([srm.u_to_row[int(u)] for u in t_uids], dtype=np.int32)
    row_to_pos = {int(r): i for i, r in enumerate(t_rows)}
    ub_sims = compute_user_similarities(srm, t_rows, measures=(best_ub["method"],))
    b_ub = None if best_ub["beta"] == "none" else int(best_ub["beta"])
    ds_ub = apply_discount(ub_sims[best_ub["method"]], ub_sims["n"], b_ub)
    with S.StageWatch() as sw_ub_pred:
        pred_ub = predict_ub_pairs(
            srm, test_pairs, row_to_pos, ds_ub, ub_sims["n"], best_ub["method"],
            k=int(best_ub["k"]), pc_mean_v=ub_sims.get("PC_mean_v")
        )

    lbl_ub = f"Best UB ({best_ub['method']}, beta={best_ub['beta']}, k={best_ub['k']})"
    lbl_ib = "Undiscounted IB (ACOS, beta=none, k=10)"
    comp = pd.DataFrame([
        {**score_predictions(pred_ub, lbl_ub), "prediction_seconds": sw_ub_pred.wall},
        {**score_predictions(pred_ib, lbl_ib), "prediction_seconds": sw_ib_pred.wall},
    ]).merge(score_common_subset({lbl_ub: pred_ub, lbl_ib: pred_ib}), on="config")
    S.write_csv(comp, OUT_DIR / "item_vs_best_user_cs1.csv")
    S.write_csv(comp, S.FINAL_FOLDER / "R5_item_based_cf.csv")

    # Tasks 7 & 8: Substantial prediction disagreements and multi-factor attribution
    both = pred_ub.merge(pred_ib, on=["user_id", "item_id", "rating"], suffixes=("_UB", "_IB")).dropna(
        subset=["pred_UB", "pred_IB"]
    ).copy()
    both["abs_gap"] = (both["pred_UB"] - both["pred_IB"]).abs()
    corr_ub_ib = float(both["pred_UB"].corr(both["pred_IB"])) if len(both) > 1 else np.nan

    # Compute mean common raters of contributing IB neighbors and user/item rating stats
    u_sd_arr = np.sqrt(np.maximum(np.asarray(srm.C_sq.sum(axis=1)).ravel() / np.maximum(srm.user_counts, 1), 0.0))
    ib_common_means = []
    u_means_l, u_sds_l, i_means_l = [], [], []
    for _, r_ in both.iterrows():
        u_row = srm.u_to_row[int(r_["user_id"])]
        i_col = srm.i_to_col[int(r_["item_id"])]
        pos = col_to_pos[i_col]
        u_items_set = set(srm.user_slice(u_row)[0].tolist())
        contrib_cols = [int(jc) for jc in item_lists_k10[i_col] if int(jc) in u_items_set]
        ib_common_means.append(float(ov_mat[pos, contrib_cols].mean()) if contrib_cols else 0.0)
        u_means_l.append(float(srm.user_means[u_row]))
        u_sds_l.append(float(u_sd_arr[u_row]))
        i_means_l.append(float(srm.item_means[i_col]))

    both["IB_mean_common_raters"] = ib_common_means
    both["user_mean"] = u_means_l
    both["user_sd"] = u_sds_l
    both["item_mean"] = i_means_l
    both["title"] = both["item_id"].map(title_map)

    cutoff = DISAGREEMENT_CUTOFF
    dis = both[both["abs_gap"] >= cutoff].sort_values("abs_gap", ascending=False, kind="stable").copy()
    if len(dis) < 3 and len(both) >= 5:
        cutoff = float(both["abs_gap"].nlargest(5).min())
        dis = both[both["abs_gap"] >= cutoff - 1e-9].sort_values("abs_gap", ascending=False, kind="stable").copy()

    factor_tally = {"neighborhood composition": 0, "item overlap": 0, "user rating behavior": 0}
    reasons = []
    for _, r_ in dis.iterrows():
        mechs = []
        if min(int(r_["n_contrib_UB"]), int(r_["n_contrib_IB"])) <= 2:
            mechs.append("neighborhood composition (<=2 contributors)")
            factor_tally["neighborhood composition"] += 1
        if float(r_["IB_mean_common_raters"]) < 15.0:
            mechs.append("item overlap (<15 common raters)")
            factor_tally["item overlap"] += 1
        if abs(float(r_["user_mean"]) - float(r_["item_mean"])) >= 0.65 or float(r_["user_sd"]) >= 1.05:
            mechs.append("user rating behavior (scale offset / high SD)")
            factor_tally["user rating behavior"] += 1
        if not mechs:
            mechs.append("neighborhood composition (divergent user vs item peer weights)")
            factor_tally["neighborhood composition"] += 1
        reasons.append("; ".join(mechs))
    dis["attributed_mechanisms"] = reasons
    S.write_csv(dis, OUT_DIR / "substantial_disagreements.csv")

    ub_closer_pct = float(
        100.0 * ((dis["rating"] - dis["pred_UB"]).abs() < (dis["rating"] - dis["pred_IB"]).abs()).mean()
    ) if len(dis) > 0 else 0.0

    # Fig 13: UB vs undiscounted IB scatter
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    normal = both[both["abs_gap"] < cutoff]
    ax.scatter(normal["pred_UB"], normal["pred_IB"], s=22, alpha=0.55, color="#2b6cb0",
               label=f"Agreement < {cutoff:.2f} ({len(normal)} pairs)")
    if len(dis) > 0:
        ax.scatter(dis["pred_UB"], dis["pred_IB"], s=40, color="#c53030", marker="D",
                   label=f"Substantial disagreement >= {cutoff:.2f} ({len(dis)} pairs)")
    ax.plot([1, 5], [1, 5], "--", color="black", lw=1.0)
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_yticks([1, 2, 3, 4, 5])
    ax.set(xlim=(0.9, 5.15), ylim=(0.85, 5.75),
           title=f"Best UB vs. Undiscounted IB Predictions (r = {corr_ub_ib:.2f})",
           xlabel=lbl_ub, ylabel=lbl_ib)
    ax.legend(fontsize=7.8, loc="upper left", framealpha=0.92)
    S.export_plot(fig, OUT_DIR / "fig13_ub_vs_ib_scatter.png")

    S.write_json({
        "item_similarity_seconds": sw_ib_sim.wall,
        "n_evaluated_items": int(len(eval_cols)),
        "frequent_threshold_q90": q90,
        "infrequent_upper_cutoff": float(max(q33, 15.0)),
        "comparison": comp.to_dict(orient="records"),
        "disagreements": {
            "n_common_predicted": int(len(both)),
            "cutoff": float(cutoff),
            "n_substantial": int(len(dis)),
            "pct_substantial": float(100.0 * len(dis) / max(len(both), 1)),
            "corr_ub_ib": corr_ub_ib,
            "ub_closer_pct": ub_closer_pct,
            "factor_counts": factor_tally,
        },
    }, OUT_DIR / "cs1_item_summary.json")
    print(f"Saved IB CS1 outputs | Undiscounted IB cov={comp.iloc[1]['coverage_pct']:.1f}% | Disagreements={len(dis)}/{len(both)}")


if __name__ == "__main__":
    main()
