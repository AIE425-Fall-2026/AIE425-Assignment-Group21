"""
AIE425 Intelligent Recommender Systems - Fall 2026/2027
Assignment 1: Neighborhood and Clustering-Based Collaborative Filtering
Group 21 Members:
  - Mahmoud Adel (223105471) - Team Leader - Track A
  - Esmail hamed (223105568) - Track B (Lead: Section 1 Part 2)
  - Mohamed Adel (223105470) - Track C
Module: section1_statistical_analysis/part2_corating_reliability.py

Implements Section ONE Part 2 (Tasks 1-7, quantitative backing for Q1.4-Q1.6,
five documented counterexamples R2, and the Section 1 diagnostic conclusion)
on the MovieLens 1M 80% training matrix.
Outputs: results/section1/part2/* and results/final/R2_similarity_counterexamples.csv
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import settings as S
from utils.sparse_matrix import build_split_matrix, read_target_users, read_movies_catalog
from utils.cf_math import compute_user_similarities

OUT_DIR = S.SEC1_FOLDER / "part2"


def _pair_corated_table(srm, movies_map, u_row: int, v_row: int) -> pd.DataFrame:
    iu, ru = srm.user_slice(u_row)
    iv, rv = srm.user_slice(v_row)
    du = dict(zip(iu.tolist(), ru.tolist()))
    dv = dict(zip(iv.tolist(), rv.tolist()))
    common_cols = sorted(set(du) & set(dv))
    rows = []
    for c in common_cols:
        iid = int(srm.item_ids[c])
        rows.append({
            "item_id": iid,
            "title": movies_map.get(iid, f"Movie {iid}"),
            "r_target": float(du[c]),
            "r_candidate": float(dv[c]),
            "abs_diff": abs(float(du[c]) - float(dv[c])),
        })
    return pd.DataFrame(rows)


def _quick_rc_pc(x: np.ndarray, y: np.ndarray):
    den_rc = np.sqrt(np.dot(x, x) * np.dot(y, y))
    rc = float(np.clip(np.dot(x, y) / den_rc, -1.0, 1.0)) if den_rc > S.ZERO_TOL else np.nan
    if len(x) < 2:
        return rc, np.nan
    dx, dy = x - x.mean(), y - y.mean()
    vx, vy = np.dot(dx, dx), np.dot(dy, dy)
    pc = float(np.clip(np.dot(dx, dy) / np.sqrt(vx * vy), -1.0, 1.0)) if (vx > S.ZERO_TOL and vy > S.ZERO_TOL) else np.nan
    return rc, pc


def main():
    S.section_header("SECTION 1 - PART 2: Co-Rating Evidence & Similarity Reliability")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    srm = build_split_matrix("train")
    targets = read_target_users()
    movies = read_movies_catalog()
    movies_map = dict(zip(movies["item_id"].astype(int), movies["title"].astype(str)))

    t_uids = targets["user_id"].to_numpy(dtype=np.int32)
    t_rows = np.array([srm.u_to_row[int(u)] for u in t_uids], dtype=np.int32)

    sims = compute_user_similarities(srm, t_rows, measures=("RC", "MC", "PC"))
    ov_mat = sims["n"]
    rc_mat = sims["RC"]
    mc_mat = sims["MC"]
    pc_mat = sims["PC"]

    # Build flat table of all target-candidate pairs (excluding self-pairs)
    self_mask = t_rows[:, None] == np.arange(srm.m)[None, :]
    n_counts_all = srm.user_counts

    # Task 1: Per-target co-rating summary
    per_target_rows = []
    for idx, (uid, u_row) in enumerate(zip(t_uids, t_rows)):
        ov_1d = ov_mat[idx][~self_mask[idx]]
        ge1 = ov_1d[ov_1d >= 1]
        ge2 = ov_1d[ov_1d >= S.MIN_OVERLAP]
        per_target_rows.append({
            "target_user": int(uid),
            "activity_group": str(targets.loc[targets["user_id"] == uid, "activity_group"].iloc[0]),
            "n_train": int(srm.user_counts[u_row]),
            "candidates_total": int(len(ov_1d)),
            "candidates_overlap_ge1": int(len(ge1)),
            "candidates_eligible_ge2": int(len(ge2)),
            "pct_zero_overlap": float(100.0 * np.mean(ov_1d == 0)),
            "mean_corated_ge1": float(ge1.mean()) if len(ge1) else 0.0,
            "mean_corated_eligible_ge2": float(ge2.mean()) if len(ge2) else 0.0,
            "median_corated_eligible_ge2": float(np.median(ge2)) if len(ge2) else 0.0,
            "max_corated": int(ov_1d.max()),
        })
    per_target_df = pd.DataFrame(per_target_rows)
    S.write_csv(per_target_df, OUT_DIR / "corating_stats_per_target.csv")

    # Vectorized DataFrame over all eligible (n >= 2) target-candidate pairs
    ti_idx, cj_idx = np.where((ov_mat >= S.MIN_OVERLAP) & (~self_mask))
    t_row_vec = t_rows[ti_idx]
    ov_vec = ov_mat[ti_idx, cj_idx].astype(np.int32)
    nt_vec = n_counts_all[t_row_vec]
    nc_vec = n_counts_all[cj_idx]
    jac_vec = ov_vec / (nt_vec + nc_vec - ov_vec)

    el_df = pd.DataFrame({
        "target_user": srm.user_ids[t_row_vec],
        "candidate_user": srm.user_ids[cj_idx],
        "n_corated": ov_vec,
        "n_target": nt_vec,
        "n_candidate": nc_vec,
        "jaccard": jac_vec,
        "RC": rc_mat[ti_idx, cj_idx],
        "MC": mc_mat[ti_idx, cj_idx],
        "PC": pc_mat[ti_idx, cj_idx],
    })

    S.write_csv(el_df, OUT_DIR / "eligible_pair_similarities.csv.gz")
    pc_valid = el_df["PC"].dropna()
    n_defined_pc = int(len(pc_valid))
    pct_neg_pc = float(100.0 * (pc_valid < 0.0).mean())

    # Tasks 2, 3 & 4: 5 small-overlap high-RC pairs vs 5 large-overlap pairs with Jaccard
    small_pool = el_df[el_df["n_corated"].isin([2, 3]) & (el_df["RC"] >= 0.999)].sort_values(
        ["RC", "jaccard", "target_user", "candidate_user"], ascending=[False, True, True, True], kind="stable"
    )
    small_5 = small_pool.drop_duplicates("target_user").head(5).copy()
    small_5["regime"] = "small_overlap"

    large_pool = el_df[(el_df["n_corated"] >= 80) & el_df["PC"].notna()].sort_values(
        ["n_corated", "target_user"], ascending=[False, True], kind="stable"
    )
    large_5 = large_pool.drop_duplicates("target_user").head(5).copy()
    large_5["regime"] = "large_overlap"

    comp_10 = pd.concat([small_5, large_5], ignore_index=True)[
        ["regime", "target_user", "candidate_user", "n_corated", "n_target", "n_candidate", "jaccard", "RC", "MC", "PC"]
    ]
    S.write_csv(comp_10, OUT_DIR / "selected_pairs_small_vs_large_overlap.csv")

    detail_frames = []
    for _, r_ in small_5.iterrows():
        dt = _pair_corated_table(srm, movies_map, srm.u_to_row[int(r_["target_user"])], srm.u_to_row[int(r_["candidate_user"])])
        dt.insert(0, "candidate_user", int(r_["candidate_user"]))
        dt.insert(0, "target_user", int(r_["target_user"]))
        detail_frames.append(dt)
    small_details = pd.concat(detail_frames, ignore_index=True)
    S.write_csv(small_details, OUT_DIR / "small_overlap_corated_ratings.csv")

    # Task 5: Scatter plot of Raw Cosine vs # co-rated items (low vs high overlap)
    el_df["overlap_tier"] = np.where(
        el_df["n_corated"] <= 5,
        "low (2-5)",
        np.where(el_df["n_corated"] <= 20, "medium (6-20)", "high (>20)"),
    )
    tier_rows = []
    for tier in ("low (2-5)", "medium (6-20)", "high (>20)"):
        sub = el_df[el_df["overlap_tier"] == tier]
        tier_rows.append({
            "overlap_tier": tier,
            "n_pairs": int(len(sub)),
            "share_pct": float(100.0 * len(sub) / len(el_df)),
            "mean_RC": float(sub["RC"].mean()),
            "sd_RC": float(sub["RC"].std(ddof=0)),
            "pct_RC_ge_099": float(100.0 * (sub["RC"] >= 0.99).mean()),
            "mean_MC": float(sub["MC"].dropna().mean()),
            "mean_PC": float(sub["PC"].dropna().mean()),
            "sd_PC": float(sub["PC"].dropna().std(ddof=0)),
        })
    tier_df = pd.DataFrame(tier_rows)
    S.write_csv(tier_df, OUT_DIR / "cosine_by_overlap_tier.csv")

    sp_ov_rc = float(stats.spearmanr(el_df["n_corated"], el_df["RC"]).statistic)
    rng = np.random.default_rng(S.RANDOM_SEED)
    samp_idx = rng.choice(len(el_df), size=min(18000, len(el_df)), replace=False)
    samp = el_df.iloc[samp_idx]

    fig, ax = plt.subplots(figsize=(7.0, 4.1))
    palette = {"low (2-5)": "#c53030", "medium (6-20)": "#dd6b20", "high (>20)": "#2b6cb0"}
    for tier in ("low (2-5)", "medium (6-20)", "high (>20)"):
        st = samp[samp["overlap_tier"] == tier]
        ax.scatter(st["n_corated"], st["RC"], s=9, alpha=0.35, color=palette[tier], label=f"{tier} (mean RC={el_df[el_df['overlap_tier']==tier]['RC'].mean():.3f})")
    ax.set_xscale("log")
    ax.set_title(rf"Raw Cosine vs. Co-Rated Overlap (Spearman $\rho = {sp_ov_rc:.3f}$; $n = {len(samp):,}$ of {len(el_df):,} pairs)")
    ax.set_xlabel(r"# Co-Rated Movies $|I_u \cap I_v|$ (log scale)")
    ax.set_ylabel("Raw Cosine Similarity")
    ax.legend(fontsize=8, loc="lower left")
    S.export_plot(fig, OUT_DIR / "fig06_rc_vs_overlap.png")

    # Task 6: Raw Cosine vs Jaccard similarity
    sp_rc_jac = float(stats.spearmanr(el_df["RC"], el_df["jaccard"]).statistic)
    pr_rc_jac = float(stats.pearsonr(el_df["RC"], el_df["jaccard"]).statistic)
    rc_q90 = float(el_df["RC"].quantile(0.90))
    jac_q90 = float(el_df["jaccard"].quantile(0.90))
    hi_rc = el_df["RC"] >= rc_q90
    hi_jac = el_df["jaccard"] >= jac_q90
    ctab = pd.crosstab(hi_rc.rename("RC_top10pct"), hi_jac.rename("Jaccard_top10pct")).reset_index()
    S.write_csv(ctab, OUT_DIR / "rc_vs_jaccard_crosstab.csv")
    pct_top_rc_in_top_jac = float(100.0 * (hi_rc & hi_jac).sum() / max(hi_rc.sum(), 1))

    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    hb = ax.hexbin(el_df["jaccard"], el_df["RC"], gridsize=42, bins="log", cmap="viridis", mincnt=1)
    fig.colorbar(hb, ax=ax, label="# pairs (log scale)")
    ax.set_title(rf"Raw Cosine vs. Jaccard Set Overlap (Spearman $\rho = {sp_rc_jac:.3f}$)")
    ax.set_xlabel(r"Jaccard Similarity $|I_u \cap I_v| / |I_u \cup I_v|$")
    ax.set_ylabel("Raw Cosine Similarity")
    S.export_plot(fig, OUT_DIR / "fig07_rc_vs_jaccard.png")

    # Task 7: High rating agreement on common items but low Jaccard overlap
    cand_t7 = el_df[(el_df["n_corated"] >= 5) & (el_df["jaccard"] <= 0.03)].sort_values(
        "RC", ascending=False, kind="stable"
    ).head(2500)
    agree_list = []
    for _, r_ in cand_t7.iterrows():
        dt = _pair_corated_table(srm, movies_map, srm.u_to_row[int(r_["target_user"])], srm.u_to_row[int(r_["candidate_user"])])
        mad = float(dt["abs_diff"].mean())
        exact_pct = float(100.0 * (dt["abs_diff"] == 0).mean())
        agree_list.append({
            "target_user": int(r_["target_user"]),
            "candidate_user": int(r_["candidate_user"]),
            "n_corated": int(r_["n_corated"]),
            "n_target": int(r_["n_target"]),
            "n_candidate": int(r_["n_candidate"]),
            "jaccard": float(r_["jaccard"]),
            "RC": float(r_["RC"]),
            "PC": float(r_["PC"]) if pd.notna(r_["PC"]) else np.nan,
            "mean_abs_diff": mad,
            "exact_match_pct": exact_pct,
        })
    agree_df = pd.DataFrame(agree_list).sort_values(
        ["mean_abs_diff", "n_corated", "jaccard"], ascending=[True, False, True], kind="stable"
    ).drop_duplicates("target_user").head(5).reset_index(drop=True)
    S.write_csv(agree_df, OUT_DIR / "high_agreement_low_overlap.csv")

    # Q1.4 empirical proof pair: RC == 1.0 with minimal Jaccard
    q14_row = el_df[el_df["RC"] >= 0.999999].sort_values("jaccard", kind="stable").iloc[0]
    q14_dt = _pair_corated_table(srm, movies_map, srm.u_to_row[int(q14_row["target_user"])], srm.u_to_row[int(q14_row["candidate_user"])])

    # Q1.5 empirical subset-stability simulation (n = 3 vs n = 30 draws from high-overlap pairs)
    deep_pairs = el_df[(el_df["n_corated"] >= 60) & el_df["PC"].notna()].sort_values(
        "n_corated", ascending=False, kind="stable"
    ).drop_duplicates("target_user").head(10)
    sim_rows = []
    for _, r_ in deep_pairs.iterrows():
        dt = _pair_corated_table(srm, movies_map, srm.u_to_row[int(r_["target_user"])], srm.u_to_row[int(r_["candidate_user"])])
        xv = dt["r_target"].to_numpy(dtype=np.float64)
        yv = dt["r_candidate"].to_numpy(dtype=np.float64)
        for k_draw in (3, 30):
            rc_draws, pc_draws = [], []
            for _ in range(500):
                pick = rng.choice(len(xv), size=k_draw, replace=False)
                rc_d, pc_d = _quick_rc_pc(xv[pick], yv[pick])
                rc_draws.append(rc_d)
                pc_draws.append(pc_d)
            pc_arr = np.asarray(pc_draws, dtype=np.float64)
            sim_rows.append({
                "subset_size": k_draw,
                "RC_sd": float(np.nanstd(rc_draws)),
                "PC_sd": float(np.nanstd(pc_arr)),
                "PC_undefined_pct": float(100.0 * np.isnan(pc_arr).mean()),
            })
    q15_df = pd.DataFrame(sim_rows).groupby("subset_size", as_index=False).mean()
    S.write_csv(q15_df, OUT_DIR / "q15_subset_stability.csv")

    # Q1.6 counterexample: more co-rated items with LOWER raw cosine + incremental trace
    t0_uid = int(small_5.iloc[0]["target_user"])
    few_pair = el_df[(el_df["target_user"] == t0_uid) & (el_df["n_corated"] == 3) & (el_df["RC"] >= 0.999)].iloc[0]
    many_pair = el_df[(el_df["target_user"] == t0_uid) & (el_df["n_corated"] >= 25)].sort_values("RC", kind="stable").iloc[0]

    inc_src = deep_pairs.iloc[0]
    inc_dt = _pair_corated_table(srm, movies_map, srm.u_to_row[int(inc_src["target_user"])], srm.u_to_row[int(inc_src["candidate_user"])])
    xv_i, yv_i = inc_dt["r_target"].to_numpy(), inc_dt["r_candidate"].to_numpy()
    rc_seq = [float(np.dot(xv_i[:m_i], yv_i[:m_i]) / np.sqrt(np.dot(xv_i[:m_i], xv_i[:m_i]) * np.dot(yv_i[:m_i], yv_i[:m_i])))
              for m_i in range(2, len(xv_i) + 1)]
    n_drops = int(sum(1 for a, b in zip(rc_seq, rc_seq[1:]) if b < a))

    # CE5: High Raw Cosine (>= 0.95) yet strongly negative Pearson Correlation (<= -0.75)
    anti_pool = el_df[(el_df["RC"] >= 0.95) & (el_df["PC"] <= -0.75) & (el_df["n_corated"] >= 4)].sort_values(
        ["PC", "n_corated"], ascending=[True, False], kind="stable"
    )
    ce5_row = anti_pool.iloc[0]
    ce5_dt = _pair_corated_table(srm, movies_map, srm.u_to_row[int(ce5_row["target_user"])], srm.u_to_row[int(ce5_row["candidate_user"])])

    # Five documented counterexamples (R2)
    trio_p1 = pd.read_csv(S.SEC1_FOLDER / "part1" / "three_same_mean_users.csv")
    trio_pw = pd.read_csv(S.SEC1_FOLDER / "part1" / "three_users_pairwise.csv")
    ab_pw = trio_pw.iloc[0]
    c_max_jac = float(trio_pw.iloc[1:]["jaccard"].max())
    s0 = small_5.iloc[0]
    ag0 = agree_df.iloc[0]
    r2_ces = [
        {
            "id": "CE1",
            "claim_refuted": "Near-unity raw cosine similarity guarantees reliable shared taste",
            "evidence": (
                f"Users {int(s0['target_user'])} & {int(s0['candidate_user'])} achieve RC = {s0['RC']:.4f} "
                f"from only n = {int(s0['n_corated'])} co-rated movies (Jaccard = {s0['jaccard']:.4f})."
            ),
        },
        {
            "id": "CE2",
            "claim_refuted": "High rating similarity implies high Jaccard overlap of watched movies",
            "evidence": (
                f"Users {int(ag0['target_user'])} & {int(ag0['candidate_user'])} agree with mean |diff| = "
                f"{ag0['mean_abs_diff']:.2f} and RC = {ag0['RC']:.4f} across n = {int(ag0['n_corated'])} movies, "
                f"yet Jaccard = {ag0['jaccard']:.4f}."
            ),
        },
        {
            "id": "CE3",
            "claim_refuted": "Increasing the number of co-rated items necessarily increases cosine similarity",
            "evidence": (
                f"For target {t0_uid}, candidate {int(few_pair['candidate_user'])} (n = {int(few_pair['n_corated'])}) "
                f"has RC = {few_pair['RC']:.4f} whereas candidate {int(many_pair['candidate_user'])} "
                f"(n = {int(many_pair['n_corated'])}) has RC = {many_pair['RC']:.4f}; Spearman(n, RC) = {sp_ov_rc:.3f}."
            ),
        },
        {
            "id": "CE4",
            "claim_refuted": "Users with the same average rating share similar movie preferences",
            "evidence": (
                "Full-dataset users " + ", ".join(
                    f"{int(r['user_id'])} (mean={r['mean_rating']:.3f}, SD={r['sd_rating']:.2f})"
                    for _, r in trio_p1.iterrows()
                ) + f" share ~3.60 averages yet diverge: {int(trio_p1.iloc[0]['user_id'])} & {int(trio_p1.iloc[1]['user_id'])} "
                f"correlate negatively (PC = {ab_pw['pearson_on_common']:.3f} across {int(ab_pw['n_corated'])} shared films), "
                f"while {int(trio_p1.iloc[2]['user_id'])} has minimal catalog overlap with both (Jaccard <= {c_max_jac:.4f})."
            ),
        },
        {
            "id": "CE5",
            "claim_refuted": "Raw cosine near +1 implies positive preference correlation",
            "evidence": (
                f"Users {int(ce5_row['target_user'])} & {int(ce5_row['candidate_user'])} (n = {int(ce5_row['n_corated'])}) "
                f"yield RC = {ce5_row['RC']:.4f} while symmetric Pearson = {ce5_row['PC']:.4f} "
                f"(ratings {ce5_dt['r_target'].astype(int).tolist()} vs {ce5_dt['r_candidate'].astype(int).tolist()})."
            ),
        },
    ]
    r2_df = pd.DataFrame(r2_ces)
    S.write_csv(r2_df, OUT_DIR / "five_counterexamples.csv")
    S.write_csv(r2_df, S.FINAL_FOLDER / "R2_similarity_counterexamples.csv")

    p1_sum = S.read_json(S.SEC1_FOLDER / "part1" / "part1_summary.json")
    cat_map = {g["category"]: g["share_users_pct"] for g in p1_sum["rater_categories"]["groups"]}

    ov_q = np.quantile(el_df["n_corated"], [0.10, 0.25, 0.50, 0.75, 0.90, 0.99])
    part2_summary = {
        "n_total_candidate_pairs": int(len(t_uids) * (srm.m - 1)),
        "n_pairs_overlap_ge1": int(((ov_mat >= 1) & (~self_mask)).sum()),
        "n_eligible_pairs_ge2": int(len(el_df)),
        "pct_zero_overlap_candidates": float(100.0 * ((ov_mat == 0) & (~self_mask)).sum() / (len(t_uids) * (srm.m - 1))),
        "n_defined_PC_pairs": n_defined_pc,
        "pct_negative_defined_PC": pct_neg_pc,
        "eligible_overlap_distribution": {
            "mean": float(el_df["n_corated"].mean()),
            "median": float(ov_q[2]),
            "max": int(el_df["n_corated"].max()),
            "q10": float(ov_q[0]),
            "q25": float(ov_q[1]),
            "q75": float(ov_q[3]),
            "q90": float(ov_q[4]),
            "q99": float(ov_q[5]),
            "pct_le_5": float(100.0 * (el_df["n_corated"] <= 5).mean()),
            "pct_le_10": float(100.0 * (el_df["n_corated"] <= 10).mean()),
            "pct_ge_20": float(100.0 * (el_df["n_corated"] >= 20).mean()),
            "pct_ge_40": float(100.0 * (el_df["n_corated"] >= 40).mean()),
        },
        "spearman_overlap_vs_RC": sp_ov_rc,
        "pct_RC_eq_1_at_n2": float(100.0 * (el_df.loc[el_df["n_corated"] == 2, "RC"] >= 0.9999).mean()),
        "rc_vs_jaccard": {
            "spearman": sp_rc_jac,
            "pearson": pr_rc_jac,
            "rc_top10_threshold": rc_q90,
            "jaccard_top10_threshold": jac_q90,
            "pct_top10_RC_also_top10_jaccard": pct_top_rc_in_top_jac,
        },
        "q14_empirical": {
            "target_user": int(q14_row["target_user"]),
            "candidate_user": int(q14_row["candidate_user"]),
            "n_corated": int(q14_row["n_corated"]),
            "n_target": int(q14_row["n_target"]),
            "n_candidate": int(q14_row["n_candidate"]),
            "RC": float(q14_row["RC"]),
            "jaccard": float(q14_row["jaccard"]),
            "target_ratings": q14_dt["r_target"].astype(int).tolist(),
            "candidate_ratings": q14_dt["r_candidate"].astype(int).tolist(),
        },
        "q15_stability": q15_df.to_dict(orient="records"),
        "q16_evidence": {
            "target_user": t0_uid,
            "few_candidate": int(few_pair["candidate_user"]),
            "few_n": int(few_pair["n_corated"]),
            "few_RC": float(few_pair["RC"]),
            "many_candidate": int(many_pair["candidate_user"]),
            "many_n": int(many_pair["n_corated"]),
            "many_RC": float(many_pair["RC"]),
            "incremental_pair": f"{int(inc_src['target_user'])}-{int(inc_src['candidate_user'])}",
            "incremental_steps": int(len(rc_seq)),
            "incremental_drops": n_drops,
            "incremental_RC_start": float(rc_seq[0]),
            "incremental_RC_end": float(rc_seq[-1]),
        },
        "high_RC_neg_PC_summary": {
            "count_RC_ge_095_PC_le_neg05": int(((el_df["RC"] >= 0.95) & (el_df["PC"] <= -0.5)).sum()),
            "example_target": int(ce5_row["target_user"]),
            "example_candidate": int(ce5_row["candidate_user"]),
            "example_n": int(ce5_row["n_corated"]),
            "example_RC": float(ce5_row["RC"]),
            "example_MC": float(ce5_row["MC"]),
            "example_PC": float(ce5_row["PC"]),
            "r_target": ce5_dt["r_target"].astype(int).tolist(),
            "r_candidate": ce5_dt["r_candidate"].astype(int).tolist(),
        },
        "diagnostic_conclusion": {
            "sparsity_and_overlap": (
                f"Active matrix sparsity is {p1_sum['matrix']['sparsity_pct']:.3f}% (train density "
                f"{prep_train_density(srm):.3f}%); median eligible overlap is {ov_q[2]:.0f} movies and "
                f"{100.0*(el_df['n_corated']<=5).mean():.1f}% of eligible pairs share <= 5 movies."
            ),
            "positivity_inflation": (
                f"{p1_sum['distribution_shape']['share_4_and_5_pct']:.1f}% of ratings are 4 or 5 stars, "
                f"inflating low-overlap raw cosine (mean RC = {tier_df.iloc[0]['mean_RC']:.3f} for n <= 5)."
            ),
            "scale_heterogeneity": (
                f"User means span {p1_sum['user_mean_range'][0]:.2f}-{p1_sum['user_mean_range'][1]:.2f} "
                f"({cat_map['strict']:.1f}% strict, {cat_map['moderate']:.1f}% moderate, {cat_map['generous']:.1f}% generous), "
                "requiring mean-centering in Section 2."
            ),
            "popularity_skew": (
                f"Top 10% of movies attract {p1_sum['top10pct_items']['share_of_all_ratings_pct']:.1f}% of all ratings, "
                "so item-item overlaps on popular movies will be dense while tail items need discounting."
            ),
            "beta_grid_alignment": (
                "The prescribed beta grid {5, 10, 20, 40} spans the 25th-to-90th percentiles of observed user overlaps, "
                "predicting strong neighbor replacement under significance weighting."
            ),
        },
    }
    S.write_json(part2_summary, OUT_DIR / "part2_summary.json")
    print(f"Saved Part 2 outputs to {OUT_DIR} | Eligible pairs = {len(el_df):,} | Neg PC = {pct_neg_pc:.1f}%")


def prep_train_density(srm) -> float:
    return float(100.0 * srm.R.nnz / (srm.m * srm.n))


if __name__ == "__main__":
    main()
