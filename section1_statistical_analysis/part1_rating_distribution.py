"""
AIE425 Intelligent Recommender Systems - Fall 2026/2027
Assignment 1: Neighborhood and Clustering-Based Collaborative Filtering
Group 21 Members:
  - Mahmoud Adel (223105471) - Team Leader - Track A (Lead: Section 1 Part 1)
  - Esmail hamed (223105568) - Track B
  - Mohamed Adel (223105470) - Track C
Module: section1_statistical_analysis/part1_rating_distribution.py

Implements Section ONE Part 1 (Tasks 1-8 and quantitative backing for Q1.1-Q1.3)
on the complete cleaned MovieLens 1M dataset.
Outputs: results/section1/part1/* and results/final/R1_dataset_profile.csv
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import settings as S

OUT_DIR = S.SEC1_FOLDER / "part1"
STRICT_UPPER = 3.40
GENEROUS_LOWER = 3.90


def _symmetric_pcc(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2:
        return np.nan
    da = a - a.mean()
    db = b - b.mean()
    va = float(np.dot(da, da))
    vb = float(np.dot(db, db))
    if va <= S.ZERO_TOL or vb <= S.ZERO_TOL:
        return np.nan
    return float(np.clip(np.dot(da, db) / np.sqrt(va * vb), -1.0, 1.0))


def main():
    S.section_header("SECTION 1 - PART 1: Rating Distribution & User Behavior (MovieLens 1M)")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    ratings = pd.read_csv(S.CLEAN_RATINGS_GZ)
    movies = pd.read_csv(S.CLEAN_MOVIES_CSV)
    prep = S.read_json(S.PREP_SUMMARY_JSON)

    m_users = int(ratings["user_id"].nunique())
    n_items = int(ratings["item_id"].nunique())
    n_ratings = int(len(ratings))
    total_cells = m_users * n_items
    density_pct = 100.0 * n_ratings / total_cells
    sparsity_pct = (1.0 - n_ratings / total_cells) * 100.0

    # Task 1: Per-user, per-item, and global rating distributions
    u_stats = (
        ratings.groupby("user_id")["rating"]
        .agg(n_ratings="size", mean_rating="mean", sd_rating=lambda s: float(np.std(s, ddof=0)),
             min_rating="min", max_rating="max")
        .reset_index()
    )
    i_stats = (
        ratings.groupby("item_id")["rating"]
        .agg(n_ratings="size", mean_rating="mean", sd_rating=lambda s: float(np.std(s, ddof=0)),
             min_rating="min", max_rating="max")
        .reset_index()
        .merge(movies[["item_id", "title", "genres"]], on="item_id", how="left")
    )
    S.write_csv(u_stats, OUT_DIR / "user_rating_stats.csv")
    S.write_csv(i_stats, OUT_DIR / "item_rating_stats.csv")

    g_dist = (
        ratings["rating"]
        .value_counts()
        .reindex([1, 2, 3, 4, 5], fill_value=0)
        .rename_axis("rating")
        .reset_index(name="count")
    )
    g_dist["percentage"] = 100.0 * g_dist["count"] / n_ratings
    g_dist["cumulative_pct"] = g_dist["percentage"].cumsum()
    S.write_csv(g_dist, OUT_DIR / "global_rating_distribution.csv")

    # Consolidated R1 profile table
    r1_rows = [
        {"metric": "Users (m)", "value": m_users},
        {"metric": "Active rated movies (n)", "value": n_items},
        {"metric": "Catalog movies (including 0-rating cold-start)", "value": int(len(movies))},
        {"metric": "Observed ratings (N_r)", "value": n_ratings},
        {"metric": "Matrix density (%)", "value": density_pct},
        {"metric": "Matrix sparsity (%)", "value": sparsity_pct},
        {"metric": "Density + Sparsity (%)", "value": density_pct + sparsity_pct},
        {"metric": "Global rating mean", "value": float(ratings["rating"].mean())},
        {"metric": "Global rating SD", "value": float(ratings["rating"].std(ddof=0))},
        {"metric": "Global rating median", "value": float(ratings["rating"].median())},
        {"metric": "Ratings per user (min / median / mean / max)",
         "value": f"{int(u_stats['n_ratings'].min())} / {u_stats['n_ratings'].median():.1f} / {u_stats['n_ratings'].mean():.2f} / {int(u_stats['n_ratings'].max())}"},
        {"metric": "Ratings per movie (min / median / mean / max)",
         "value": f"{int(i_stats['n_ratings'].min())} / {i_stats['n_ratings'].median():.1f} / {i_stats['n_ratings'].mean():.2f} / {int(i_stats['n_ratings'].max())}"},
    ]
    S.write_csv(pd.DataFrame(r1_rows), S.FINAL_FOLDER / "R1_dataset_profile.csv")

    # Task 3 plots: Fig 1 global distribution, Fig 2 entity distributions
    pct_45 = float(g_dist.loc[g_dist["rating"].isin([4, 5]), "percentage"].sum())
    pct_12 = float(g_dist.loc[g_dist["rating"].isin([1, 2]), "percentage"].sum())
    mode_rating = int(g_dist.sort_values("count", ascending=False).iloc[0]["rating"])
    skew_val = float(stats.skew(ratings["rating"].to_numpy(dtype=np.float64)))

    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    bars = ax.bar(g_dist["rating"].astype(str), g_dist["percentage"], color="#2b6cb0", edgecolor="#1a365d", width=0.6)
    for b, cnt, pct in zip(bars, g_dist["count"], g_dist["percentage"]):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6,
                f"{pct:.1f}%\n({cnt:,})", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, g_dist["percentage"].max() * 1.18)
    ax.set_title(f"MovieLens 1M Global Rating Distribution (mean = {ratings['rating'].mean():.2f}, skew = {skew_val:.2f})")
    ax.set_xlabel("Star Rating (1-5)")
    ax.set_ylabel("Share of Observed Ratings (%)")
    S.export_plot(fig, OUT_DIR / "fig01_rating_distribution.png")

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6))
    axes[0].hist(u_stats["n_ratings"], bins=45, color="#3182ce", edgecolor="white", log=True)
    axes[0].set(title="Ratings per User (log frequency)", xlabel="# Ratings by User", ylabel="# Users (log)")
    axes[1].hist(i_stats["n_ratings"], bins=45, color="#dd6b20", edgecolor="white", log=True)
    axes[1].set(title="Ratings per Movie (log frequency)", xlabel="# Ratings on Movie", ylabel="# Movies (log)")
    axes[2].hist(u_stats["mean_rating"], bins=36, color="#2f855a", edgecolor="white", alpha=0.85, label="Users")
    axes[2].hist(i_stats["mean_rating"], bins=36, color="#c53030", edgecolor="white", alpha=0.55, label="Movies")
    axes[2].set(title="Mean Rating Distributions", xlabel="Mean Rating", ylabel="Count")
    axes[2].legend(fontsize=8)
    S.export_plot(fig, OUT_DIR / "fig02_entity_distributions.png")

    # Task 4: Top 10% most frequently rated items
    i_sorted = i_stats.sort_values(["n_ratings", "item_id"], ascending=[False, True], kind="stable").reset_index(drop=True)
    n_top10 = int(np.ceil(0.10 * n_items))
    top10_items = i_sorted.head(n_top10).copy()
    top10_share_pct = 100.0 * float(top10_items["n_ratings"].sum()) / n_ratings
    S.write_csv(top10_items, OUT_DIR / "top10pct_popular_movies.csv")

    cum_items_pct = 100.0 * np.arange(1, n_items + 1) / n_items
    cum_ratings_pct = 100.0 * i_sorted["n_ratings"].cumsum().to_numpy() / n_ratings
    fig, ax = plt.subplots(figsize=(6.4, 3.7))
    ax.plot(cum_items_pct, cum_ratings_pct, color="#2b6cb0", lw=2.2, label="Observed rating concentration")
    ax.plot([0, 100], [0, 100], "--", color="gray", lw=1.1, label="Uniform popularity baseline")
    ax.axvline(10.0, color="#c53030", ls=":", lw=1.4)
    ax.axhline(top10_share_pct, color="#c53030", ls=":", lw=1.4)
    ax.scatter([10.0], [top10_share_pct], color="#c53030", zorder=5,
               label=f"Top 10% ({n_top10} movies) = {top10_share_pct:.1f}% of ratings")
    ax.set(title="Long-Tail Popularity Concentration Across Movies",
           xlabel="Top % of Rated Movies (ordered by rating count)",
           ylabel="Cumulative Share of Observed Ratings (%)")
    ax.legend(fontsize=8, loc="lower right")
    S.export_plot(fig, OUT_DIR / "fig03_popularity_concentration.png")

    # Tasks 5 & 6: Categorize users into strict, moderate, generous
    u_stats["category"] = np.where(
        u_stats["mean_rating"] < STRICT_UPPER,
        "strict",
        np.where(u_stats["mean_rating"] > GENEROUS_LOWER, "generous", "moderate"),
    )
    cat_rows = []
    for cat in ("strict", "moderate", "generous"):
        sub = u_stats[u_stats["category"] == cat]
        cat_rows.append({
            "category": cat,
            "rule": (f"mean < {STRICT_UPPER:.2f}" if cat == "strict"
                     else (f"mean > {GENEROUS_LOWER:.2f}" if cat == "generous"
                           else f"{STRICT_UPPER:.2f} <= mean <= {GENEROUS_LOWER:.2f}")),
            "n_users": int(len(sub)),
            "share_users_pct": float(100.0 * len(sub) / m_users),
            "share_ratings_pct": float(100.0 * sub["n_ratings"].sum() / n_ratings),
            "mean_of_user_means": float(sub["mean_rating"].mean()),
            "mean_activity": float(sub["n_ratings"].mean()),
            "median_activity": float(sub["n_ratings"].median()),
            "iqr_activity": float(sub["n_ratings"].quantile(0.75) - sub["n_ratings"].quantile(0.25)),
        })
    cat_df = pd.DataFrame(cat_rows)
    S.write_csv(cat_df, OUT_DIR / "rater_categories.csv")
    kw_stat, kw_p = stats.kruskal(
        *[u_stats.loc[u_stats["category"] == c, "n_ratings"].to_numpy() for c in ("strict", "moderate", "generous")]
    )

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6))
    colors_c = ["#c53030", "#2b6cb0", "#2f855a"]
    axes[0].bar(cat_df["category"], cat_df["share_users_pct"], color=colors_c, edgecolor="black", width=0.55)
    for idx, r_ in cat_df.iterrows():
        axes[0].text(idx, r_["share_users_pct"] + 0.8, f"{r_['share_users_pct']:.1f}%\n({int(r_['n_users']):,})",
                     ha="center", va="bottom", fontsize=8)
    axes[0].set_ylim(0, cat_df["share_users_pct"].max() * 1.2)
    axes[0].set(title="User Proportions by Rating Habit Category", xlabel="Rater Category", ylabel="% of Users")

    box_data = [u_stats.loc[u_stats["category"] == c, "n_ratings"].to_numpy() for c in ("strict", "moderate", "generous")]
    bp = axes[1].boxplot(box_data, tick_labels=["strict", "moderate", "generous"], patch_artist=True, showfliers=False)
    for patch, col in zip(bp["boxes"], colors_c):
        patch.set_facecolor(col)
        patch.set_alpha(0.65)
    axes[1].set(title=f"Rating Activity by Category (Kruskal-Wallis H = {kw_stat:.1f})",
                xlabel="Rater Category", ylabel="# Observed Ratings (outliers hidden)")
    S.export_plot(fig, OUT_DIR / "fig04_rater_behavior.png")

    # Task 7: Activity vs average rating
    r_lin, p_lin = stats.pearsonr(np.log10(u_stats["n_ratings"]), u_stats["mean_rating"])
    rho_sp, p_sp = stats.spearmanr(u_stats["n_ratings"], u_stats["mean_rating"])
    u_stats["act_decile"] = pd.qcut(u_stats["n_ratings"], 10, duplicates="drop")
    dec_trend = u_stats.groupby("act_decile", observed=True).agg(
        med_count=("n_ratings", "median"), mean_avg=("mean_rating", "mean")
    ).reset_index()

    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    hb = ax.hexbin(u_stats["n_ratings"], u_stats["mean_rating"], xscale="log", gridsize=36,
                   cmap="YlGnBu", bins="log", mincnt=1)
    fig.colorbar(hb, ax=ax, label="# users (log scale)")
    ax.plot(dec_trend["med_count"], dec_trend["mean_avg"], "o-", color="#c53030", lw=2.0,
            label="Decile mean trend")
    ax.set(title=rf"User Activity vs. Mean Rating (Spearman $\rho = {rho_sp:.3f}$, Pearson $r_{{\log}} = {r_lin:.3f}$)",
           xlabel="# Ratings per User (log scale)", ylabel="User Mean Rating")
    ax.legend(fontsize=8.5, loc="lower left")
    S.export_plot(fig, OUT_DIR / "fig05_activity_vs_mean.png")

    # Task 8: Three users with nearly identical average ratings (~3.60) but different rating histories
    band = u_stats[(u_stats["mean_rating"] >= 3.595) & (u_stats["mean_rating"] <= 3.605) & (u_stats["n_ratings"] >= 40)].copy()
    band = band.sort_values("sd_rating", kind="stable").reset_index(drop=True)
    # Pick lowest-SD consistent rater, highest-SD polarized rater, and a third user with different item set
    u_low_sd = int(band.iloc[0]["user_id"])
    u_high_sd = int(band.iloc[-1]["user_id"])

    by_user_items = ratings[ratings["user_id"].isin(band["user_id"])].groupby("user_id")
    set_a = set(by_user_items.get_group(u_low_sd)["item_id"].tolist())
    set_b = set(by_user_items.get_group(u_high_sd)["item_id"].tolist())
    best_c, best_ov = None, 10**9
    for uid_cand in band.iloc[len(band)//3 : 2*len(band)//3]["user_id"]:
        uid_c = int(uid_cand)
        if uid_c in (u_low_sd, u_high_sd):
            continue
        sc = set(by_user_items.get_group(uid_c)["item_id"].tolist())
        ov_tot = len(sc & set_a) + len(sc & set_b)
        if ov_tot < best_ov:
            best_ov = ov_tot
            best_c = uid_c

    trio_ids = [("A", u_low_sd), ("B", u_high_sd), ("C", best_c)]
    trio_rows = []
    trio_maps = {}
    for label, uid in trio_ids:
        sub_r = ratings[ratings["user_id"] == uid]
        vc = sub_r["rating"].value_counts().reindex([1, 2, 3, 4, 5], fill_value=0)
        trio_maps[label] = dict(zip(sub_r["item_id"].astype(int), sub_r["rating"].astype(float)))
        trio_rows.append({
            "label": label,
            "user_id": uid,
            "n_ratings": int(len(sub_r)),
            "mean_rating": float(sub_r["rating"].mean()),
            "sd_rating": float(np.std(sub_r["rating"], ddof=0)),
            "pct_1_or_5": float(100.0 * (vc[1] + vc[5]) / len(sub_r)),
            "hist_1_to_5": "/".join(str(int(vc[k])) for k in (1, 2, 3, 4, 5)),
        })
    trio_df = pd.DataFrame(trio_rows)
    S.write_csv(trio_df, OUT_DIR / "three_same_mean_users.csv")

    pair_rows = []
    for (la, ua), (lb, ub) in ((trio_ids[0], trio_ids[1]), (trio_ids[0], trio_ids[2]), (trio_ids[1], trio_ids[2])):
        ma, mb = trio_maps[la], trio_maps[lb]
        common = sorted(set(ma) & set(mb))
        union = len(set(ma) | set(mb))
        jac = len(common) / union if union else 0.0
        if len(common) > 0:
            xa = np.array([ma[i] for i in common], dtype=np.float64)
            xb = np.array([mb[i] for i in common], dtype=np.float64)
            mad = float(np.mean(np.abs(xa - xb)))
            pcc = _symmetric_pcc(xa, xb)
        else:
            mad = np.nan
            pcc = np.nan
        pair_rows.append({
            "pair": f"{la}-{lb} ({ua}-{ub})",
            "n_corated": int(len(common)),
            "jaccard": float(jac),
            "mean_abs_diff": mad,
            "pearson_on_common": pcc,
        })
    S.write_csv(pd.DataFrame(pair_rows), OUT_DIR / "three_users_pairwise.csv")

    # Q1.3 evidence: item with 2 ratings averaging 5.0 vs high-support item (~4.3) with >= 500 ratings
    two_five = i_stats[(i_stats["n_ratings"] == 2) & (np.isclose(i_stats["mean_rating"], 5.0))].sort_values("item_id")
    popular_43 = i_stats[(i_stats["n_ratings"] >= 500) & (i_stats["mean_rating"].between(4.25, 4.35))].sort_values(
        "n_ratings", ascending=False
    )
    global_mu = float(ratings["rating"].mean())
    m_prior = 10.0

    def _item_ci_and_damped(item_row):
        iid = int(item_row["item_id"])
        vals = ratings.loc[ratings["item_id"] == iid, "rating"].to_numpy(dtype=np.float64)
        n_v = len(vals)
        mu_v = float(vals.mean())
        sd_v = float(np.std(vals, ddof=1)) if n_v > 1 else 0.0
        if sd_v <= S.ZERO_TOL:
            ci_lo, ci_hi = mu_v, mu_v  # degenerate zero-width interval due to 0 sample variance
        else:
            se = sd_v / np.sqrt(n_v)
            t_crit = float(stats.t.ppf(0.975, df=n_v - 1))
            ci_lo, ci_hi = mu_v - t_crit * se, mu_v + t_crit * se
        damped = float((n_v * mu_v + m_prior * global_mu) / (n_v + m_prior))
        return {
            "item_id": iid,
            "title": str(item_row["title"]),
            "n_ratings": int(n_v),
            "sample_mean": mu_v,
            "sample_sd": sd_v,
            "t_ci95_low": float(ci_lo),
            "t_ci95_high": float(ci_hi),
            "damped_mean_m10": damped,
        }

    q13_examples = {}
    if len(two_five) > 0:
        q13_examples["two_rater_5_star_movie"] = _item_ci_and_damped(two_five.iloc[0])
    if len(popular_43) > 0:
        q13_examples["high_support_43_movie"] = _item_ci_and_damped(popular_43.iloc[0])

    part1_summary = {
        "matrix": {
            "m_users": m_users,
            "n_items": n_items,
            "n_catalog_movies": int(len(movies)),
            "n_unrated_catalog_movies": int(prep["cleaning"]["catalog_movies_unrated_cold_start"]),
            "n_ratings": n_ratings,
            "density_pct": float(density_pct),
            "sparsity_pct": float(sparsity_pct),
            "sum_density_sparsity": float(density_pct + sparsity_pct),
        },
        "distribution_shape": {
            "classification": (
                "negatively skewed unimodal distribution (mode at 4 = 34.89%, followed by 3 = 26.11% and 5 = 22.63%; "
                "57.52% of ratings are 4-5, neither U-shaped nor monotonically rising to 5)"
            ),
            "global_mean": global_mu,
            "global_sd": float(ratings["rating"].std(ddof=0)),
            "global_median": float(ratings["rating"].median()),
            "mode_rating": mode_rating,
            "skewness": skew_val,
            "share_4_and_5_pct": pct_45,
            "share_1_and_2_pct": pct_12,
        },
        "top10pct_items": {
            "n_top10_items": n_top10,
            "share_of_all_ratings_pct": float(top10_share_pct),
            "most_rated_movie": {
                "item_id": int(i_sorted.iloc[0]["item_id"]),
                "title": str(i_sorted.iloc[0]["title"]),
                "n_ratings": int(i_sorted.iloc[0]["n_ratings"]),
                "mean_rating": float(i_sorted.iloc[0]["mean_rating"]),
            },
        },
        "rater_categories": {
            "strict_cutoff": STRICT_UPPER,
            "generous_cutoff": GENEROUS_LOWER,
            "kruskal_wallis_H": float(kw_stat),
            "kruskal_wallis_p": float(kw_p),
            "groups": cat_rows,
        },
        "activity_vs_mean": {
            "pearson_log10_count_vs_mean": float(r_lin),
            "pearson_p": float(p_lin),
            "spearman_count_vs_mean": float(rho_sp),
            "spearman_p": float(p_sp),
        },
        "user_mean_range": [float(u_stats["mean_rating"].min()), float(u_stats["mean_rating"].max())],
        "q13_reliability_comparison": q13_examples,
    }
    S.write_json(part1_summary, OUT_DIR / "part1_summary.json")
    print(f"Saved Part 1 outputs to {OUT_DIR} | Top-10% share = {top10_share_pct:.2f}% | rho(activity, mean) = {rho_sp:.3f}")


if __name__ == "__main__":
    main()
