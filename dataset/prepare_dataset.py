"""
AIE425 Intelligent Recommender Systems - Fall 2026/2027
Assignment 1: Neighborhood and Clustering-Based Collaborative Filtering
Group 21 Members:
  - Mahmoud Adel (223105471) - Team Leader - Track A
  - Esmail hamed (223105568) - Track B
  - Mohamed Adel (223105470) - Track C
Module: dataset/prepare_dataset.py (Track D - MovieLens 1M Cleaning, Splits & Target Selection)

Executes Section 2.3 experimental preparation on the complete MovieLens 1M dataset:
  1. Validates records (integer IDs, valid catalog links, integer ratings in [1, 5]) and audits
     duplicates on (user_id, item_id) using Unix timestamp recency conflict resolution.
  2. Cleans movie and user metadata tables (extracting release year, genre count, 0 missing cells),
     documenting the 177 zero-rating cold-start catalog movies separately from the 3,706 rated movies.
  3. Reserves 20% of observed ratings as a fixed test set (seed 425) with representation-preserving
     swap repair so that 100% of test users and 100% of test items appear in training while retaining
     an exact 20.000% test fraction.
  4. Reserves 20% of the 80% training split as validation data (subtrain -> valid, seed 425) with the
     same representation-preserving swap guarantee.
  5. Selects 30 activity-stratified target users (10 low, 10 medium, 10 high training activity),
     each having >= 20 training ratings and >= 10 eligible test ratings (and >= 5 validation ratings).
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import settings as S
from utils.sparse_matrix import SparseRatingMatrix


def _load_raw_movielens():
    if not S.RAW_RATINGS_DAT.exists() or not S.RAW_MOVIES_DAT.exists() or not S.RAW_USERS_DAT.exists():
        raise FileNotFoundError(
            f"Missing MovieLens 1M raw files in {S.DATASET_FOLDER}. "
            f"Download ml-1m.zip from {S.DATASET_SOURCE_URL} and place ratings.dat, movies.dat, users.dat in dataset/."
        )
    ratings = pd.read_csv(
        S.RAW_RATINGS_DAT,
        sep="::",
        engine="python",
        names=["user_id", "item_id", "rating", "timestamp"],
        encoding="latin-1",
    )
    movies = pd.read_csv(
        S.RAW_MOVIES_DAT,
        sep="::",
        engine="python",
        names=["item_id", "title", "genres"],
        encoding="latin-1",
    )
    users = pd.read_csv(
        S.RAW_USERS_DAT,
        sep="::",
        engine="python",
        names=["user_id", "gender", "age", "occupation", "zip_code"],
        dtype={"zip_code": str},
        encoding="latin-1",
    )
    return ratings, movies, users


def _clean_records(ratings: pd.DataFrame, movies: pd.DataFrame, users: pd.DataFrame):
    raw_n = int(len(ratings))
    valid_movie_ids = set(movies["item_id"].dropna().astype(int).tolist())
    valid_user_ids = set(users["user_id"].dropna().astype(int).tolist())

    cond_non_null = ratings[["user_id", "item_id", "rating", "timestamp"]].notna().all(axis=1)
    cond_pos_ids = (ratings["user_id"] > 0) & (ratings["item_id"] > 0)
    cond_in_catalog = ratings["item_id"].isin(valid_movie_ids) & ratings["user_id"].isin(valid_user_ids)
    cond_rating_scale = ratings["rating"].isin([1, 2, 3, 4, 5])

    valid_mask = cond_non_null & cond_pos_ids & cond_in_catalog & cond_rating_scale
    invalid_removed = int((~valid_mask).sum())
    clean = ratings.loc[valid_mask].copy()
    clean["user_id"] = clean["user_id"].astype(np.int32)
    clean["item_id"] = clean["item_id"].astype(np.int32)
    clean["rating"] = clean["rating"].astype(np.int8)
    clean["timestamp"] = clean["timestamp"].astype(np.int64)

    # Sort chronologically so latest timestamp wins if any duplicate (user_id, item_id) exists
    clean = clean.sort_values(["timestamp", "user_id", "item_id"], kind="stable").reset_index(drop=True)
    dup_mask = clean.duplicated(subset=["user_id", "item_id"], keep=False)
    dup_rows = clean.loc[dup_mask].copy()
    S.write_csv(dup_rows, S.SPLITS_FOLDER / "duplicate_audit.csv")

    before_dedup = len(clean)
    clean = clean.drop_duplicates(subset=["user_id", "item_id"], keep="last").reset_index(drop=True)
    duplicates_removed = int(before_dedup - len(clean))

    # Clean movies metadata (extract release year, count genres, mark whether rated)
    rated_item_set = set(clean["item_id"].unique().tolist())
    m_clean = movies.copy()
    m_clean["item_id"] = m_clean["item_id"].astype(np.int32)
    m_clean["title"] = m_clean["title"].fillna("Unknown Title").astype(str).str.strip()
    m_clean["genres"] = m_clean["genres"].fillna("Unknown").astype(str).str.strip()
    years = m_clean["title"].str.extract(r"\((\d{4})\)\s*$")[0]
    m_clean["release_year_missing"] = years.isna()
    m_clean["release_year"] = years.fillna("unknown")
    m_clean["n_genres"] = m_clean["genres"].apply(lambda g: 0 if g == "Unknown" else len(g.split("|")))
    m_clean["has_observed_ratings"] = m_clean["item_id"].isin(rated_item_set)

    u_clean = users.copy()
    u_clean["user_id"] = u_clean["user_id"].astype(np.int32)
    u_clean["gender"] = u_clean["gender"].fillna("U").astype(str)
    u_clean["zip_code"] = u_clean["zip_code"].fillna("unknown").astype(str)

    report = {
        "raw_ratings_count": raw_n,
        "invalid_records_removed": invalid_removed,
        "duplicate_user_item_removed": duplicates_removed,
        "duplicate_resolution_rule": "Sort ascending by Unix timestamp and retain the most recent rating record per (user_id, item_id).",
        "clean_ratings_count": int(len(clean)),
        "active_users": int(clean["user_id"].nunique()),
        "active_rated_movies": int(clean["item_id"].nunique()),
        "catalog_movies_total": int(len(m_clean)),
        "catalog_movies_unrated_cold_start": int((~m_clean["has_observed_ratings"]).sum()),
        "clean_movies_missing_cells": int(m_clean.isna().sum().sum()),
        "clean_users_missing_cells": int(u_clean.isna().sum().sum()),
    }
    return clean, m_clean, u_clean, report


def _constrained_holdout_split(df: pd.DataFrame, holdout_frac: float, rng: np.random.Generator):
    """Split df into (train_df, holdout_df) with exact holdout count AND 100% user/item presence in train.

    Step A: draw an exact round(N * holdout_frac) random permutation candidate holdout set.
    Step B: any holdout observation whose user or item has 0 remaining train observations is moved back
            to train; to preserve the exact 20% holdout size, an equal number of randomly chosen train
            observations whose user AND item each have >= 2 train observations are swapped into holdout.
    """
    n_total = len(df)
    n_hold = int(round(n_total * holdout_frac))
    perm = rng.permutation(n_total)
    in_hold = np.zeros(n_total, dtype=bool)
    in_hold[perm[:n_hold]] = True

    uids = df["user_id"].to_numpy()
    iids = df["item_id"].to_numpy()

    # Track per-user and per-item counts in train
    u_uniq, u_inv = np.unique(uids, return_inverse=True)
    i_uniq, i_inv = np.unique(iids, return_inverse=True)
    u_tr_cnt = np.bincount(u_inv[~in_hold], minlength=len(u_uniq))
    i_tr_cnt = np.bincount(i_inv[~in_hold], minlength=len(i_uniq))

    repaired_back = 0
    for idx in perm[:n_hold]:
        ui, ii = u_inv[idx], i_inv[idx]
        if u_tr_cnt[ui] == 0 or i_tr_cnt[ii] == 0:
            in_hold[idx] = False
            u_tr_cnt[ui] += 1
            i_tr_cnt[ii] += 1
            repaired_back += 1

    # Swap an equal number of safe train indices (u_tr_cnt >= 2 and i_tr_cnt >= 2) into holdout
    swapped_out = 0
    if repaired_back > 0:
        for idx in perm[n_hold:]:
            if swapped_out >= repaired_back:
                break
            ui, ii = u_inv[idx], i_inv[idx]
            if not in_hold[idx] and u_tr_cnt[ui] >= 2 and i_tr_cnt[ii] >= 2:
                in_hold[idx] = True
                u_tr_cnt[ui] -= 1
                i_tr_cnt[ii] -= 1
                swapped_out += 1

    train_df = df.loc[~in_hold].reset_index(drop=True)
    hold_df = df.loc[in_hold].reset_index(drop=True)
    assert swapped_out == repaired_back and len(hold_df) == n_hold, "Exact holdout repair failed"
    assert (u_tr_cnt > 0).all() and (i_tr_cnt > 0).all(), "Training coverage repair failed"
    stats = {
        "train_rows": int(len(train_df)),
        "holdout_rows": int(len(hold_df)),
        "holdout_fraction": float(len(hold_df) / n_total),
        "train_unique_users": int(train_df["user_id"].nunique()),
        "train_unique_items": int(train_df["item_id"].nunique()),
        "holdout_unique_users": int(hold_df["user_id"].nunique()),
        "holdout_unique_items": int(hold_df["item_id"].nunique()),
        "repaired_to_preserve_coverage": int(repaired_back),
        "swapped_to_preserve_exact_ratio": int(swapped_out),
    }
    return train_df, hold_df, stats


def _select_stratified_targets(train_df: pd.DataFrame, test_df: pd.DataFrame, valid_df: pd.DataFrame, subtrain_df: pd.DataFrame):
    """Select 30 target users (10 low, 10 medium, 10 high training activity) with >=20 train and >=10 test ratings."""
    tr_cnt = train_df.groupby("user_id").size().rename("n_train")
    te_cnt = test_df.groupby("user_id").size().rename("n_test")
    va_cnt = valid_df.groupby("user_id").size().rename("n_valid")
    sub_cnt = subtrain_df.groupby("user_id").size().rename("n_subtrain")
    tr_mean = train_df.groupby("user_id")["rating"].mean().rename("train_mean")
    tr_sd = train_df.groupby("user_id")["rating"].std(ddof=0).rename("train_sd")

    summary = pd.concat([tr_cnt, te_cnt, va_cnt, sub_cnt, tr_mean, tr_sd], axis=1).fillna(0).reset_index()
    for col in ("n_train", "n_test", "n_valid", "n_subtrain"):
        summary[col] = summary[col].astype(int)

    q1, q2 = np.quantile(summary["n_train"], [1.0 / 3.0, 2.0 / 3.0])
    summary["activity_group"] = np.where(
        summary["n_train"] <= q1,
        "low",
        np.where(summary["n_train"] <= q2, "medium", "high"),
    )

    eligible = summary[
        (summary["n_train"] >= S.MIN_TRAIN_RATINGS_TARGET)
        & (summary["n_test"] >= S.MIN_TEST_RATINGS_TARGET)
        & (summary["n_subtrain"] >= 15)
        & (summary["n_valid"] >= 5)
    ].copy()

    rng = np.random.default_rng(S.RANDOM_SEED)
    picked = []
    per_tier = S.TARGET_USER_COUNT // 3
    for tier in ("low", "medium", "high"):
        pool = eligible[eligible["activity_group"] == tier].sort_values("user_id", kind="stable")
        if len(pool) < per_tier:
            raise RuntimeError(f"Insufficient eligible target users in tier {tier}: {len(pool)}")
        chosen_ids = rng.choice(pool["user_id"].to_numpy(), size=per_tier, replace=False)
        picked.append(pool[pool["user_id"].isin(chosen_ids)])

    targets = pd.concat(picked, ignore_index=True).sort_values(["activity_group", "n_train", "user_id"], kind="stable").reset_index(drop=True)
    return targets, {"tertile_cutoffs_n_train": [float(q1), float(q2)], "eligible_pool_size": int(len(eligible))}


def _partition_matches(parent, left, right):
    """Exact record equality plus unique user-item membership, not just equal counts."""
    cols = ["user_id", "item_id", "rating", "timestamp"]
    joined = pd.concat([left[cols], right[cols]], ignore_index=True)
    return (len(joined) == len(parent)
            and not joined.duplicated(["user_id", "item_id"]).any()
            and parent[cols].sort_values(cols).reset_index(drop=True).equals(
                joined.sort_values(cols).reset_index(drop=True)))


def main():
    S.section_header("STEP 0: MovieLens 1M Data Cleaning, Sparse Matrix & Splits (Seed = 425)")
    S.init_result_folders()

    raw_ratings, raw_movies, raw_users = _load_raw_movielens()
    clean_ratings, clean_movies, clean_users, clean_info = _clean_records(raw_ratings, raw_movies, raw_users)

    clean_ratings.to_csv(S.CLEAN_RATINGS_GZ, index=False, compression="gzip")
    S.write_csv(clean_movies, S.CLEAN_MOVIES_CSV)
    S.write_csv(clean_users, S.CLEAN_USERS_CSV)

    rng = np.random.default_rng(S.RANDOM_SEED)
    train_df, test_df, test_split_info = _constrained_holdout_split(clean_ratings, S.TEST_RATIO, rng)
    subtrain_df, valid_df, valid_split_info = _constrained_holdout_split(train_df, S.VALID_RATIO, rng)

    for name, df in (("train", train_df), ("test", test_df), ("subtrain", subtrain_df), ("valid", valid_df)):
        df[["user_id", "item_id", "rating", "timestamp"]].to_csv(
            S.SPLITS_FOLDER / f"{name}.csv.gz", index=False, compression="gzip"
        )

    targets, target_meta = _select_stratified_targets(train_df, test_df, valid_df, subtrain_df)
    S.write_csv(targets, S.SPLITS_FOLDER / "target_users.csv")

    # Save fixed evaluation pair sets for the 30 target users
    t_set = set(targets["user_id"].tolist())
    test_target_pairs = test_df[test_df["user_id"].isin(t_set)][["user_id", "item_id", "rating"]].sort_values(
        ["user_id", "item_id"], kind="stable"
    ).reset_index(drop=True)
    valid_target_pairs = valid_df[valid_df["user_id"].isin(t_set)][["user_id", "item_id", "rating"]].sort_values(
        ["user_id", "item_id"], kind="stable"
    ).reset_index(drop=True)
    S.write_csv(test_target_pairs, S.SPLITS_FOLDER / "target_test_pairs.csv")
    S.write_csv(valid_target_pairs, S.SPLITS_FOLDER / "target_valid_pairs.csv")

    # Build sparse matrix & run automated integrity verification checks
    srm_full = SparseRatingMatrix(clean_ratings)
    srm_train = SparseRatingMatrix(train_df, srm_full.user_ids, srm_full.item_ids)

    checks = {
        "min_users_ge_1000": bool(srm_full.m >= 1000),
        "min_items_ge_500": bool(srm_full.n >= 500),
        "min_ratings_ge_100000": bool(len(clean_ratings) >= 100000),
        "ratings_integer_1_to_5": bool(set(clean_ratings["rating"].unique()).issubset({1, 2, 3, 4, 5})),
        "no_duplicate_user_item": bool(not clean_ratings.duplicated(["user_id", "item_id"]).any()),
        "zero_missing_cells_movies_clean": bool(clean_movies.isna().sum().sum() == 0),
        "zero_missing_cells_users_clean": bool(clean_users.isna().sum().sum() == 0),
        "train_test_disjoint_and_exhaustive": bool(_partition_matches(clean_ratings, train_df, test_df)),
        "subtrain_valid_disjoint_and_exhaustive": bool(_partition_matches(train_df, subtrain_df, valid_df)),
        "every_test_user_in_train": bool(set(test_df["user_id"]).issubset(set(train_df["user_id"]))),
        "every_test_item_in_train": bool(set(test_df["item_id"]).issubset(set(train_df["item_id"]))),
        "every_valid_user_in_subtrain": bool(set(valid_df["user_id"]).issubset(set(subtrain_df["user_id"]))),
        "every_valid_item_in_subtrain": bool(set(valid_df["item_id"]).issubset(set(subtrain_df["item_id"]))),
        "thirty_targets_selected": bool(len(targets) == 30),
        "targets_ge_20_train": bool((targets["n_train"] >= 20).all()),
        "targets_ge_10_test": bool((targets["n_test"] >= 10).all()),
        "ten_targets_per_activity_group": bool(targets["activity_group"].value_counts().to_dict() == {"low": 10, "medium": 10, "high": 10}),
        "exact_rounded_holdout_counts": bool(len(test_df) == round(len(clean_ratings)*S.TEST_RATIO) and len(valid_df) == round(len(train_df)*S.VALID_RATIO)),
        "sparse_matrix_stores_no_zeros": bool((srm_train.R.data > 0).all()),
    }
    if not all(checks.values()):
        failed = [k for k, v in checks.items() if not v]
        raise RuntimeError(f"Dataset preparation verification failed: {failed}")

    density_active = 100.0 * len(clean_ratings) / (srm_full.m * srm_full.n)
    density_catalog = 100.0 * len(clean_ratings) / (srm_full.m * len(clean_movies))
    summary_payload = {
        "seed": S.RANDOM_SEED,
        "dataset_name": "MovieLens 1M (GroupLens Research)",
        "source_url": S.DATASET_SOURCE_URL,
        "cleaning": clean_info,
        "matrix": {
            "m_users": srm_full.m,
            "n_active_items": srm_full.n,
            "n_catalog_items": int(len(clean_movies)),
            "n_observed_ratings": int(len(clean_ratings)),
            "density_active_pct": float(density_active),
            "sparsity_active_pct": float(100.0 - density_active),
            "density_full_catalog_pct": float(density_catalog),
            "sparsity_full_catalog_pct": float(100.0 - density_catalog),
            "train_density_active_pct": float(100.0 * len(train_df) / (srm_full.m * srm_full.n)),
        },
        "splits": {
            "train_test": test_split_info,
            "subtrain_valid": valid_split_info,
        },
        "targets": {
            **target_meta,
            "n_targets": int(len(targets)),
            "n_target_test_pairs": int(len(test_target_pairs)),
            "n_target_valid_pairs": int(len(valid_target_pairs)),
            "n_target_test_unique_items": int(test_target_pairs["item_id"].nunique()),
            "n_target_valid_unique_items": int(valid_target_pairs["item_id"].nunique()),
            "n_single_rating_items_full": int((clean_ratings.groupby("item_id").size() == 1).sum()),
        },
        "verification_checks": checks,
    }
    S.write_json(summary_payload, S.PREP_SUMMARY_JSON)
    print(f"Cleaned MovieLens 1M: {srm_full.m:,} users x {srm_full.n:,} rated movies = {len(clean_ratings):,} ratings "
          f"(density {density_active:.3f}%, sparsity {100.0 - density_active:.3f}%)")
    print(f"Splits: train={len(train_df):,}, test={len(test_df):,} ({100*test_split_info['holdout_fraction']:.3f}%); "
          f"subtrain={len(subtrain_df):,}, valid={len(valid_df):,} ({100*valid_split_info['holdout_fraction']:.3f}%)")
    print(f"30 target users: {len(test_target_pairs)} test pairs, {len(valid_target_pairs)} validation pairs. All {len(checks)} checks PASSED.")


if __name__ == "__main__":
    main()
