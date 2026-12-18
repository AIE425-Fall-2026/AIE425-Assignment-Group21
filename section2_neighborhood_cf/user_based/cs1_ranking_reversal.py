"""
AIE425 Intelligent Recommender Systems - Fall 2026/2027
Assignment 1: Neighborhood and Clustering-Based Collaborative Filtering
Group 21 Members:
  - Mahmoud Adel (223105471) - Team Leader - Track A
  - Esmail hamed (223105568) - Track B
  - Mohamed Adel (223105470) - Track C (Lead: Section 2 Part 1)
Module: section2_neighborhood_cf/user_based/cs1_ranking_reversal.py

Implements Section TWO Part 1 Case Study 1: Similarity Ranking Reversal (Tasks 1-7 & Q2.1-Q2.3)
on MovieLens 1M for k = 10 undiscounted Raw Cosine (RC), Mean-Centered Cosine (MC), and
Symmetric Per-Pair Pearson Correlation (PC).
Outputs: results/section2/user_based/cs1/*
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
    select_topk_neighbors,
    predict_ub_pairs,
    score_predictions,
    score_common_subset,
)

OUT_DIR = S.SEC2_FOLDER / "user_based" / "cs1"


def _full_rank_of(cand_row: int, sim_1d: np.ndarray, ov_1d: np.ndarray):
    pos = np.where(~np.isnan(sim_1d) & (sim_1d > 0.0))[0]
    if cand_row not in pos:
        return None
    order = pos[np.lexsort((pos, -ov_1d[pos], -np.round(sim_1d[pos], 12)))]
    loc = np.where(order == cand_row)[0]
    return int(loc[0] + 1) if loc.size else None


def main():
    S.section_header("SECTION 2 - PART 1 - CS1: User-Based Similarity Ranking Reversal (k=10)")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    srm = build_split_matrix("train")
    targets = read_target_users()
    test_pairs = pd.read_csv(S.SPLITS_FOLDER / "target_test_pairs.csv")
    movies = read_movies_catalog()
    title_map = dict(zip(movies["item_id"].astype(int), movies["title"].astype(str)))

    t_uids = targets["user_id"].to_numpy(dtype=np.int32)
    t_rows = np.array([srm.u_to_row[int(u)] for u in t_uids], dtype=np.int32)
    row_to_pos = {int(r): i for i, r in enumerate(t_rows)}

    with S.StageWatch() as sw_sim:
        sims = compute_user_similarities(srm, t_rows, measures=("RC", "MC", "PC"))
    ov = sims["n"]

    # Task 3: Top-10 positive neighbors per method
    top10_map = {m: {} for m in S.UB_MEASURES}
    top10_rows = []
    prof_rows = []

    for m in S.UB_MEASURES:
        s_vals, n_vals = [], []
        for pos, (uid, u_row) in enumerate(zip(t_uids, t_rows)):
            nbrs = select_topk_neighbors(sims[m][pos], ov[pos], S.DEFAULT_TOPK)
            top10_map[m][int(u_row)] = nbrs
            for rnk, v_row in enumerate(nbrs, 1):
                sv = float(sims[m][pos, v_row])
                nv = int(ov[pos, v_row])
                s_vals.append(sv)
                n_vals.append(nv)
                top10_rows.append({
                    "method": m,
                    "target_user": int(uid),
                    "rank": rnk,
                    "neighbor_user": int(srm.user_ids[v_row]),
                    "similarity": sv,
                    "n_corated": nv,
                    "neighbor_train_mean": float(srm.user_means[v_row]),
                })
        s_arr = np.asarray(s_vals, dtype=np.float64)
        n_arr = np.asarray(n_vals, dtype=np.float64)
        prof_rows.append({
            "method": m,
            "n_selected_total": int(len(s_arr)),
            "mean_similarity": float(s_arr.mean()),
            "min_similarity": float(s_arr.min()),
            "pct_sim_ge_0999": float(100.0 * (s_arr >= 0.999).mean()),
            "mean_corated": float(n_arr.mean()),
            "median_corated": float(np.median(n_arr)),
            "pct_corated_le_3": float(100.0 * (n_arr <= 3).mean()),
        })

    S.write_csv(pd.DataFrame(top10_rows), OUT_DIR / "top10_neighbors_by_method.csv")
    prof_df = pd.DataFrame(prof_rows)
    S.write_csv(prof_df, OUT_DIR / "neighbor_profile_by_method.csv")

    # Task 4: Identify >= 5 cases where identity or ordering changes substantially
    rev_rows = []
    for pos, (uid, u_row) in enumerate(zip(t_uids, t_rows)):
        l_rc = [int(srm.user_ids[v]) for v in top10_map["RC"][int(u_row)]]
        l_mc = [int(srm.user_ids[v]) for v in top10_map["MC"][int(u_row)]]
        l_pc = [int(srm.user_ids[v]) for v in top10_map["PC"][int(u_row)]]
        s_rc, s_mc, s_pc = set(l_rc), set(l_mc), set(l_pc)
        distinct_top1 = len({l_rc[0], l_mc[0], l_pc[0]})
        shared_all3 = len(s_rc & s_mc & s_pc)
        rev_rows.append({
            "target_user": int(uid),
            "target_n_train": int(srm.user_counts[u_row]),
            "target_mean": float(srm.user_means[u_row]),
            "top1_RC": l_rc[0],
            "top1_MC": l_mc[0],
            "top1_PC": l_pc[0],
            "distinct_top1_count": distinct_top1,
            "shared_RC_MC": len(s_rc & s_mc),
            "shared_MC_PC": len(s_mc & s_pc),
            "shared_RC_PC": len(s_rc & s_pc),
            "shared_all_three": shared_all3,
            "reversal_score": (3 - shared_all3) * 10 + distinct_top1 * 5 - (len(s_rc & s_mc) + len(s_mc & s_pc) + len(s_rc & s_pc)),
        })
    rev_df = pd.DataFrame(rev_rows).sort_values(
        ["distinct_top1_count", "reversal_score", "target_user"], ascending=[False, False, True], kind="stable"
    ).reset_index(drop=True)
    S.write_csv(rev_df, OUT_DIR / "ranking_reversal_all_targets.csv")
    five_cases = rev_df.head(5).copy()
    S.write_csv(five_cases, OUT_DIR / "five_substantial_reversal_cases.csv")

    # Task 5: Complete user ratings, centering calculations, similarity scores & rankings for 2 cases
    two_cases = five_cases.head(2)
    worked_summary = []
    worked_items = []
    for case_no, (_, crow) in enumerate(two_cases.iterrows(), 1):
        uid = int(crow["target_user"])
        u_row = srm.u_to_row[uid]
        pos = row_to_pos[u_row]
        iu, ru = srm.user_slice(u_row)
        du = dict(zip(iu.tolist(), ru.tolist()))

        seen_v = []
        for m in S.UB_MEASURES:
            v0 = int(top10_map[m][u_row][0])
            if v0 not in seen_v:
                seen_v.append(v0)

        for v_row in seen_v:
            vid = int(srm.user_ids[v_row])
            iv, rv = srm.user_slice(v_row)
            dv = dict(zip(iv.tolist(), rv.tolist()))
            common_cols = sorted(set(du) & set(dv))
            ru_c = np.array([du[c] for c in common_cols], dtype=np.float64)
            rv_c = np.array([dv[c] for c in common_cols], dtype=np.float64)
            mu_u_full = float(srm.user_means[u_row])
            mu_v_full = float(srm.user_means[v_row])
            mu_u_co = float(ru_c.mean())
            mu_v_co = float(rv_c.mean())

            ranks = {}
            for m in S.UB_MEASURES:
                rnk = _full_rank_of(v_row, sims[m][pos], ov[pos])
                ranks[m] = "-" if rnk is None else (str(rnk) if rnk <= 10 else f"{rnk} (>10)")

            worked_summary.append({
                "case": case_no,
                "target_user": uid,
                "neighbor_user": vid,
                "n_corated": int(len(common_cols)),
                "n_train_u": int(len(ru)),
                "sum_r_u": float(ru.sum()),
                "n_train_v": int(len(rv)),
                "sum_r_v": float(rv.sum()),
                "mu_u_full": mu_u_full,
                "mu_v_full": mu_v_full,
                "mu_u_common": mu_u_co,
                "mu_v_common": mu_v_co,
                "RC": float(sims["RC"][pos, v_row]),
                "MC": float(sims["MC"][pos, v_row]) if not np.isnan(sims["MC"][pos, v_row]) else np.nan,
                "PC": float(sims["PC"][pos, v_row]) if not np.isnan(sims["PC"][pos, v_row]) else np.nan,
                "rank_RC": ranks["RC"],
                "rank_MC": ranks["MC"],
                "rank_PC": ranks["PC"],
            })

            for c in common_cols:
                iid = int(srm.item_ids[c])
                r_u_val = float(du[c])
                r_v_val = float(dv[c])
                worked_items.append({
                    "case": case_no,
                    "target_user": uid,
                    "neighbor_user": vid,
                    "item_id": iid,
                    "title": title_map.get(iid, f"Movie {iid}"),
                    "r_u": r_u_val,
                    "r_v": r_v_val,
                    "dev_u_full": r_u_val - mu_u_full,
                    "dev_v_full": r_v_val - mu_v_full,
                    "dev_u_common": r_u_val - mu_u_co,
                    "dev_v_common": r_v_val - mu_v_co,
                })

    S.write_csv(pd.DataFrame(worked_summary), OUT_DIR / "worked_cases_summary.csv")
    S.write_csv(pd.DataFrame(worked_items), OUT_DIR / "worked_cases_item_centering.csv")

    # Tasks 6 & 7: Generate predictions on eligible test items & compare MAE, RMSE, coverage
    pred_map = {}
    metric_rows = []
    for m in S.UB_MEASURES:
        with S.StageWatch() as sw_p:
            pr = predict_ub_pairs(
                srm, test_pairs, row_to_pos, sims[m], ov, m, k=S.DEFAULT_TOPK,
                pc_mean_v=sims.get("PC_mean_v"), neighbor_lists=top10_map[m]
            )
        pred_map[m] = pr
        S.write_csv(pr, OUT_DIR / f"predictions_test_{m}_k10.csv")
        sc = score_predictions(pr, label=m)
        sc["mean_contributors"] = float(pr.loc[pr["pred"].notna(), "n_contrib"].mean()) if sc["n_predicted"] > 0 else 0.0
        sc["prediction_seconds"] = sw_p.wall
        metric_rows.append(sc)

    comp_df = pd.DataFrame(metric_rows).merge(score_common_subset(pred_map), on="config")
    S.write_csv(comp_df, OUT_DIR / "cs1_method_comparison_test.csv")
    S.write_csv(comp_df, S.FINAL_FOLDER / "R3_user_based_cf.csv")

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.6))
    x_idx = np.arange(len(comp_df))
    w_bar = 0.26
    axes[0].bar(x_idx - w_bar, comp_df["MAE"], width=w_bar, label="MAE (own predicted)", color="#2b6cb0")
    axes[0].bar(x_idx, comp_df["RMSE"], width=w_bar, label="RMSE (own predicted)", color="#dd6b20")
    axes[0].bar(x_idx + w_bar, comp_df["MAE_common"], width=w_bar, label=f"MAE ({int(comp_df['n_common_pairs'].iloc[0])} common)", color="#2f855a")
    axes[0].set_xticks(x_idx, comp_df["config"])
    axes[0].set_ylim(0, float(comp_df[["MAE", "RMSE", "MAE_common"]].to_numpy().max()) * 1.32)
    axes[0].set(title="Undiscounted User-Based CF Accuracy (k = 10)", ylabel="Rating Error")
    axes[0].legend(fontsize=7.8, loc="upper left")

    bars_cov = axes[1].bar(comp_df["config"], comp_df["coverage_pct"], color=["#3182ce", "#d69e2e", "#38a169"], width=0.5)
    for b, cov in zip(bars_cov, comp_df["coverage_pct"]):
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{cov:.1f}%", ha="center", va="bottom", fontsize=8.5)
    axes[1].set_ylim(0, min(105, comp_df["coverage_pct"].max() * 1.22))
    axes[1].set(title="Prediction Coverage |P| / |E| (k = 10, no discount)", ylabel="Coverage (%)")
    S.export_plot(fig, OUT_DIR / "fig08_cs1_ub_comparison.png")

    # Supporting evidence for Q2.1, Q2.2, Q2.3
    self_mask = t_rows[:, None] == np.arange(srm.m)[None, :]
    pc_def_mask = (~np.isnan(sims["PC"])) & (~self_mask)
    n_pc_def = int(pc_def_mask.sum())
    opp_mask = pc_def_mask & (sims["RC"] >= 0.95) & (sims["PC"] <= -0.5)
    n_opp = int(opp_mask.sum())

    # Q2.2: per-user common-pair comparison between RC and MC
    rc_mc = pred_map["RC"].merge(pred_map["MC"], on=["user_id", "item_id", "rating"], suffixes=("_RC", "_MC")).dropna(
        subset=["pred_RC", "pred_MC"]
    )
    q22_users = []
    for uid, grp in rc_mc.groupby("user_id"):
        if len(grp) >= 2:
            e_rc = float((grp["rating"] - grp["pred_RC"]).abs().mean())
            e_mc = float((grp["rating"] - grp["pred_MC"]).abs().mean())
            if e_mc > e_rc + 1e-6:
                q22_users.append({
                    "user_id": int(uid),
                    "n_common_test": int(len(grp)),
                    "MAE_RC": e_rc,
                    "MAE_MC": e_mc,
                    "delta_MC_minus_RC": e_mc - e_rc,
                })
    q22_users.sort(key=lambda d: -d["delta_MC_minus_RC"])

    # Q2.3: pairs predicted identically (within 1e-6) despite different neighbor rankings
    mc_pc = pred_map["MC"].merge(pred_map["PC"], on=["user_id", "item_id", "rating"], suffixes=("_MC", "_PC")).dropna(
        subset=["pred_MC", "pred_PC"]
    )
    same_pred = mc_pc[np.abs(mc_pc["pred_MC"] - mc_pc["pred_PC"]) <= 1e-6]
    q23_example = same_pred.iloc[0].to_dict() if len(same_pred) > 0 else None

    cs1_summary = {
        "similarity_seconds_all_three": sw_sim.wall,
        "profiles": prof_rows,
        "comparison": comp_df.to_dict(orient="records"),
        "worked_cases": worked_summary,
        "q21": {
            "n_pc_defined_pairs": n_pc_def,
            "n_pairs_RC_ge_095_PC_le_neg05": n_opp,
            "pct_of_pc_defined": float(100.0 * n_opp / max(n_pc_def, 1)),
        },
        "q22_mc_worse_than_rc_users": q22_users,
        "q23_same_prediction_count": int(len(same_pred)),
        "q23_common_mc_pc_count": int(len(mc_pc)),
        "q23_example": q23_example,
    }
    S.write_json(cs1_summary, OUT_DIR / "cs1_summary.json")
    print(f"Saved CS1 outputs to {OUT_DIR} | Common pairs across RC/MC/PC = {int(comp_df['n_common_pairs'].iloc[0])}")


if __name__ == "__main__":
    main()
