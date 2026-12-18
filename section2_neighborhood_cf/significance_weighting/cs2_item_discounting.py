"""
AIE425 Intelligent Recommender Systems - Fall 2026/2027
Assignment 1: Neighborhood and Clustering-Based Collaborative Filtering
Group 21 Members:
  - Mahmoud Adel (223105471) - Team Leader - Track A
  - Esmail hamed (223105568) - Track B
  - Mohamed Adel (223105470) - Track C
Module: section2_neighborhood_cf/significance_weighting/cs2_item_discounting.py (Track D - Whole Group)

Implements Section TWO Part 2 Case Study 2: Item-Based Significance Weighting (Tasks 1-6 & Q2.9-Q2.12),
evaluating beta in {none, 5, 10, 20, 40} at k = 10, then k in {5, 10, 20, 40} at the validation-selected
beta, comparing best UB vs best IB on identical test observations, and evaluating discounting across
unified popularity tertiles of the unique requested test movies.
Outputs: results/section2/significance_weighting/item/* and results/section2/best_item_config.json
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
    compute_item_adjusted_cosine,
    apply_discount,
    select_topk_neighbors,
    predict_ub_pairs,
    predict_ib_pairs,
    score_predictions,
    score_common_subset,
    pick_validation_winner,
)

OUT_DIR = S.SEC2_FOLDER / "significance_weighting" / "item"
BETA_LIST = ["none"] + [str(b) for b in S.BETA_CANDIDATES]


def save_all_item_common_raters(srm, out_path):
    """Task 1: calculate common raters for every item pair on the training split."""
    incidence = srm.M.astype(np.int32)
    common_raters = (incidence.T @ incidence).toarray()
    # Counts are exact integers; preserve the original compact data format.
    if common_raters.max() > np.iinfo(np.uint16).max:
        raise ValueError("Common-rater count exceeds the uint16 output format.")
    np.savez_compressed(
        out_path, item_ids=srm.item_ids.astype(np.int64),
        common_raters=common_raters.astype(np.uint16),
    )


def main():
    S.section_header("SECTION 2 - PART 2 - CS2: Item-Based Significance Weighting")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    targets = read_target_users()
    t_uids = targets["user_id"].to_numpy(dtype=np.int32)
    t20_df = pd.read_csv(S.SEC2_FOLDER / "item_based" / "cs1" / "target_20_items.csv")

    stages = {
        "valid": (build_split_matrix("subtrain"), pd.read_csv(S.SPLITS_FOLDER / "target_valid_pairs.csv")),
        "test": (build_split_matrix("train"), pd.read_csv(S.SPLITS_FOLDER / "target_test_pairs.csv")),
    }

    stage_cache = {}
    grid_rows = []
    test_preds = {}

    for stage_name, (srm, pairs_df) in stages.items():
        req_ids = np.sort(pairs_df["item_id"].unique())
        req_cols = np.array([srm.i_to_col[int(i)] for i in req_ids if int(i) in srm.i_to_col], dtype=np.int32)
        t20_cols = np.array([srm.i_to_col[int(i)] for i in t20_df["target_item"] if int(i) in srm.i_to_col], dtype=np.int32)
        all_cols = np.unique(np.concatenate([req_cols, t20_cols]))
        col_to_pos = {int(c): p for p, c in enumerate(all_cols)}

        with S.StageWatch() as sw_sim:
            ib = compute_item_adjusted_cosine(srm, all_cols)
        acos_mat, ov_mat = ib["ACOS"], ib["n"]
        stage_cache[stage_name] = (srm, pairs_df, req_ids, req_cols, all_cols, col_to_pos, acos_mat, ov_mat)

        base_lists_10 = {
            int(c): select_topk_neighbors(acos_mat[col_to_pos[int(c)]], ov_mat[col_to_pos[int(c)]], S.DEFAULT_TOPK)
            for c in req_cols
        }
        for b_str in BETA_LIST:
            ds_mat = apply_discount(acos_mat, ov_mat, None if b_str == "none" else int(b_str))
            cur_lists = {}
            rep_pcts = []
            for c in req_cols:
                pos = col_to_pos[int(c)]
                nl = select_topk_neighbors(ds_mat[pos], ov_mat[pos], S.DEFAULT_TOPK)
                cur_lists[int(c)] = nl
                b_set = set(base_lists_10[int(c)].tolist())
                rep_pcts.append(0.0 if b_str == "none" or not b_set else 100.0 * len(b_set - set(nl.tolist())) / len(b_set))

            with S.StageWatch() as sw_p:
                pr = predict_ib_pairs(srm, pairs_df, col_to_pos, ds_mat, ov_mat, k=S.DEFAULT_TOPK, item_Lists=cur_lists)
            if stage_name == "test":
                test_preds[(b_str, S.DEFAULT_TOPK)] = pr
            sc = score_predictions(pr)
            done = pr.dropna(subset=["pred"])
            grid_rows.append({
                "stage": stage_name,
                "beta": b_str,
                "k": S.DEFAULT_TOPK,
                **sc,
                "pct_neighbors_replaced": float(np.mean(rep_pcts)) if rep_pcts else 0.0,
                "mean_contributors": float(done["n_contrib"].mean()) if len(done) else 0.0,
                "prediction_seconds": sw_p.wall,
            })

    # Select best beta on validation (k=10), then evaluate k in {5, 20, 40} at that selected beta
    df_b = pd.DataFrame(grid_rows)
    win_b, floor_b = pick_validation_winner(df_b[df_b["stage"] == "valid"])
    sel_beta = str(win_b["beta"])

    for stage_name in ("valid", "test"):
        srm, pairs_df, req_ids, req_cols, all_cols, col_to_pos, acos_mat, ov_mat = stage_cache[stage_name]
        ds_mat = apply_discount(acos_mat, ov_mat, None if sel_beta == "none" else int(sel_beta))
        for k in S.NEIGHBOR_K_GRID:
            if k == S.DEFAULT_TOPK:
                continue
            cur_lists = {}
            rep_k = []
            for c in req_cols:
                pos = col_to_pos[int(c)]
                base_k = set(select_topk_neighbors(acos_mat[pos], ov_mat[pos], k).tolist())
                nl = select_topk_neighbors(ds_mat[pos], ov_mat[pos], k)
                cur_lists[int(c)] = nl
                if base_k:
                    rep_k.append(0.0 if sel_beta == "none" else 100.0 * len(base_k - set(nl.tolist())) / len(base_k))
            with S.StageWatch() as sw_pk:
                pr = predict_ib_pairs(srm, pairs_df, col_to_pos, ds_mat, ov_mat, k=k, item_Lists=cur_lists)
            if stage_name == "test":
                test_preds[(sel_beta, int(k))] = pr
            sc = score_predictions(pr)
            done = pr.dropna(subset=["pred"])
            grid_rows.append({
                "stage": stage_name,
                "beta": sel_beta,
                "k": int(k),
                **sc,
                "pct_neighbors_replaced": float(np.mean(rep_k)) if rep_k else 0.0,
                "mean_contributors": float(done["n_contrib"].mean()) if len(done) else 0.0,
                "prediction_seconds": sw_pk.wall,
            })

    full_df = pd.DataFrame(grid_rows)
    S.write_csv(full_df, OUT_DIR / "item_discount_results.csv")

    val_k_sub = full_df[(full_df["stage"] == "valid") & (full_df["beta"] == sel_beta)]
    win_k, floor_k = pick_validation_winner(val_k_sub)
    sel_k = int(win_k["k"])
    test_best_row = full_df[(full_df["stage"] == "test") & (full_df["beta"] == sel_beta) & (full_df["k"] == sel_k)].iloc[0]

    best_ib_doc = {
        "method": "ACOS",
        "beta": sel_beta,
        "k": sel_k,
        "valid_MAE": float(win_k["MAE"]),
        "valid_RMSE": float(win_k["RMSE"]),
        "valid_coverage_pct": float(win_k["coverage_pct"]),
        "valid_coverage_floor": float(floor_k),
        "test_MAE": float(test_best_row["MAE"]),
        "test_RMSE": float(test_best_row["RMSE"]),
        "test_coverage_pct": float(test_best_row["coverage_pct"]),
        "test_n_predicted": int(test_best_row["n_predicted"]),
    }
    S.write_json(best_ib_doc, S.SEC2_FOLDER / "best_item_config.json")

    # Task 1: complete item-pair overlap counts on the full training split, saved with item IDs.
    srm_te, pairs_te, req_ids_te, req_cols_te, _, col_to_pos_te, acos_te, ov_te = stage_cache["test"]
    save_all_item_common_raters(srm_te, OUT_DIR / "all_item_common_raters.npz")

    # Task 3: overlap distribution for eligible unique requested test items.
    req_pos_te = np.array([col_to_pos_te[int(c)] for c in req_cols_te], dtype=np.int32)
    acos_req = acos_te[req_pos_te]
    ov_req = ov_te[req_pos_te]
    def_item_ovs = ov_req[~np.isnan(acos_req)]
    ov_quants = np.quantile(def_item_ovs, [0.10, 0.25, 0.50, 0.75, 0.90, 0.99])

    # Task 3: Top-10 replacement on the 20 frequent/infrequent target items across beta
    rep20_rows = []
    detail_rows = []
    for grp_name, sub20 in t20_df.groupby("group"):
        cols_g = [srm_te.i_to_col[int(i)] for i in sub20["target_item"] if int(i) in srm_te.i_to_col]
        for b_val in S.BETA_CANDIDATES:
            reps, ov_before, ov_after = [], [], []
            for c in cols_g:
                p = col_to_pos_te[c]
                b10 = select_topk_neighbors(acos_te[p], ov_te[p], 10)
                discounted = apply_discount(acos_te[p], ov_te[p], b_val)
                n10 = select_topk_neighbors(discounted, ov_te[p], 10)
                modes = [(str(b_val), n10, discounted)]
                if b_val == S.BETA_CANDIDATES[0]:
                    modes.insert(0, ("none", b10, acos_te[p]))
                for mode, neighbors, similarities in modes:
                    for rank, nc in enumerate(neighbors, start=1):
                        detail_rows.append({
                            "group": grp_name, "target_item": int(srm_te.item_ids[c]),
                            "beta": mode, "rank": rank, "neighbor_item": int(srm_te.item_ids[nc]),
                            "common_raters": int(ov_te[p, nc]),
                            "original_similarity": float(acos_te[p, nc]),
                            "discounted_similarity": float(similarities[nc]),
                        })
                if b10.size:
                    reps.append(100.0 * len(set(b10.tolist()) - set(n10.tolist())) / len(b10))
                    ov_before.append(float(ov_te[p, b10].mean()))
                if n10.size:
                    ov_after.append(float(ov_te[p, n10].mean()))
            rep20_rows.append({
                "group": grp_name,
                "beta": b_val,
                "pct_top10_replaced": float(np.mean(reps)),
                "mean_common_raters_before": float(np.mean(ov_before)),
                "mean_common_raters_after": float(np.mean(ov_after)),
            })
    S.write_csv(pd.DataFrame(detail_rows), OUT_DIR / "target20_top10_by_beta.csv")
    S.write_csv(pd.DataFrame(rep20_rows), OUT_DIR / "target20_replacement_by_beta.csv")

    # Task 5: Compare best UB and best IB on identical eligible test observations + own coverage
    best_ub = S.read_json(S.SEC2_FOLDER / "best_user_config.json")
    t_rows = np.array([srm_te.u_to_row[int(u)] for u in t_uids], dtype=np.int32)
    row_to_pos = {int(r): i for i, r in enumerate(t_rows)}
    ub_sims = compute_user_similarities(srm_te, t_rows, measures=(best_ub["method"],))
    ds_ub = apply_discount(
        ub_sims[best_ub["method"]], ub_sims["n"], None if best_ub["beta"] == "none" else int(best_ub["beta"])
    )
    pred_ub_best = predict_ub_pairs(
        srm_te, pairs_te, row_to_pos, ds_ub, ub_sims["n"], best_ub["method"],
        k=int(best_ub["k"]), pc_mean_v=ub_sims.get("PC_mean_v")
    )
    pred_ib_best = test_preds[(sel_beta, sel_k)]
    lbl_u = f"User-Based ({best_ub['method']}, beta={best_ub['beta']}, k={best_ub['k']})"
    lbl_i = f"Item-Based (ACOS, beta={sel_beta}, k={sel_k})"
    best_comp = pd.DataFrame([
        score_predictions(pred_ub_best, lbl_u),
        score_predictions(pred_ib_best, lbl_i),
    ]).merge(score_common_subset({lbl_u: pred_ub_best, lbl_i: pred_ib_best}), on="config")
    S.write_csv(best_comp, OUT_DIR / "best_user_vs_best_item_test.csv")

    # Task 6: Discounting effectiveness across unified popularity tertiles of unique requested test movies
    b_eff = int(sel_beta) if sel_beta != "none" else 20
    if (str(b_eff), 10) not in test_preds:
        ds_tmp = apply_discount(acos_te, ov_te, b_eff)
        test_preds[(str(b_eff), 10)] = predict_ib_pairs(srm_te, pairs_te, col_to_pos_te, ds_tmp, ov_te, k=10)

    req_pop_df = pd.DataFrame({
        "item_id": req_ids_te,
        "item_col": req_cols_te,
        "n_train": srm_te.item_counts[req_cols_te],
    })
    tier_labels = ["lower-popularity third", "middle third", "popular (top third)"]
    _, bin_edges = pd.qcut(req_pop_df["n_train"], q=3, retbins=True, duplicates="drop")
    bin_edges = bin_edges.astype(float)
    bin_edges[0] -= 0.5
    bin_edges[-1] += 0.5
    req_pop_df["popularity_tier"] = pd.cut(req_pop_df["n_train"], bins=bin_edges, labels=tier_labels[: len(bin_edges) - 1])

    item_rep_list = []
    for _, ir in req_pop_df.iterrows():
        p = col_to_pos_te[int(ir["item_col"])]
        b10 = select_topk_neighbors(acos_te[p], ov_te[p], 10)
        n10 = select_topk_neighbors(apply_discount(acos_te[p], ov_te[p], b_eff), ov_te[p], 10)
        rep_p = 100.0 * len(set(b10.tolist()) - set(n10.tolist())) / len(b10) if b10.size else 0.0
        ov_g = (float(ov_te[p, n10].mean()) - float(ov_te[p, b10].mean())) if (b10.size and n10.size) else 0.0
        item_rep_list.append({
            "item_id": int(ir["item_id"]),
            "popularity_tier": ir["popularity_tier"],
            "pct_replaced": rep_p,
            "common_rater_gain": ov_g,
        })
    item_rep_df = pd.DataFrame(item_rep_list).groupby("popularity_tier", observed=True, as_index=False).agg(
        n_unique_items=("item_id", "size"),
        pct_top10_replaced=("pct_replaced", "mean"),
        mean_common_rater_gain=("common_rater_gain", "mean"),
    )

    pair_m = test_preds[("none", 10)].merge(
        test_preds[(str(b_eff), 10)], on=["user_id", "item_id", "rating"], suffixes=("_none", "_disc")
    ).merge(req_pop_df[["item_id", "n_train", "popularity_tier"]], on="item_id")

    pop_rows = []
    for tier_lbl, grp in pair_m.groupby("popularity_tier", observed=True):
        both_p = grp.dropna(subset=["pred_none", "pred_disc"])
        mae0 = float((both_p["rating"] - both_p["pred_none"]).abs().mean()) if len(both_p) else np.nan
        mae1 = float((both_p["rating"] - both_p["pred_disc"]).abs().mean()) if len(both_p) else np.nan
        pop_rows.append({
            "popularity_tier": tier_lbl,
            "n_test_pairs": int(len(grp)),
            "n_train_range": f"{int(grp['n_train'].min())}-{int(grp['n_train'].max())}",
            "coverage_none_pct": float(100.0 * grp["pred_none"].notna().mean()),
            "coverage_disc_pct": float(100.0 * grp["pred_disc"].notna().mean()),
            "n_common_pairs": int(len(both_p)),
            "MAE_none_common": mae0,
            "MAE_disc_common": mae1,
            "MAE_change": (mae1 - mae0) if len(both_p) else np.nan,
        })
    pop_out = pd.DataFrame(pop_rows).merge(item_rep_df, on="popularity_tier")
    S.write_csv(pop_out, OUT_DIR / "discount_effect_by_popularity.csv")

    # Fig 14: Item-based MAE and coverage vs beta (k=10)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6))
    for st_name, style, col in (("valid", "--", "#dd6b20"), ("test", "-", "#2b6cb0")):
        sub = full_df[(full_df["stage"] == st_name) & (full_df["k"] == 10)].reset_index(drop=True)
        axes[0].plot(np.arange(len(BETA_LIST)), sub["MAE"], style, marker="o", color=col, label=f"{st_name} MAE")
        axes[1].plot(np.arange(len(BETA_LIST)), sub["coverage_pct"], style, marker="s", color=col, label=f"{st_name} coverage")
    for ax in axes:
        ax.set_xticks(np.arange(len(BETA_LIST)), BETA_LIST)
        ax.set_xlabel("Item-Pair Discount Threshold beta")
        ax.legend(fontsize=8)
    axes[0].set(title="Item-Based ACOS (k = 10): MAE vs. beta", ylabel="MAE")
    axes[1].set(title="Item-Based ACOS (k = 10): Coverage vs. beta", ylabel="Coverage (%)")
    S.export_plot(fig, OUT_DIR / "fig14_item_discounting.png")

    S.write_json({
        "n_requested_test_items": int(len(req_cols_te)),
        "defined_item_pairs_count": int(len(def_item_ovs)),
        "item_overlap_quantiles": {
            "q10": float(ov_quants[0]),
            "q25": float(ov_quants[1]),
            "median": float(ov_quants[2]),
            "q75": float(ov_quants[3]),
            "q90": float(ov_quants[4]),
            "q99": float(ov_quants[5]),
            "mean": float(def_item_ovs.mean()),
            "max": int(def_item_ovs.max()),
            "pct_lt_5": float(100.0 * (def_item_ovs < 5).mean()),
            "pct_lt_10": float(100.0 * (def_item_ovs < 10).mean()),
            "pct_lt_20": float(100.0 * (def_item_ovs < 20).mean()),
            "pct_lt_40": float(100.0 * (def_item_ovs < 40).mean()),
        },
        "selected_beta": sel_beta,
        "best_item_config": best_ib_doc,
        "best_user_vs_item": best_comp.to_dict(orient="records"),
    }, OUT_DIR / "cs2_item_summary.json")
    print(f"Best item-based config: ACOS beta={sel_beta} k={sel_k} "
          f"(test MAE={best_ib_doc['test_MAE']:.3f}, cov={best_ib_doc['test_coverage_pct']:.1f}%)")


if __name__ == "__main__":
    main()
