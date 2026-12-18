"""
AIE425 Intelligent Recommender Systems - Fall 2026/2027
Assignment 1: Neighborhood and Clustering-Based Collaborative Filtering
Group 21 Members:
  - Mahmoud Adel (223105471) - Team Leader - Track A
  - Esmail hamed (223105568) - Track B
  - Mohamed Adel (223105470) - Track C
Module: utils/cf_math.py (Track D - From-Scratch Similarity, Discounting, Prediction & Evaluation)

Implements all collaborative filtering mathematical operations directly from
Lectures L05-L09 and Assignment Section 7 without external ML/recommender libraries:
  - User-user Raw Cosine (RC), Mean-Centered Cosine (MC), Symmetric Per-Pair Pearson (PC)
  - Item-item Adjusted Cosine (ACOS) centered on each user's full training mean
  - Linear significance weighting DS = Sim * min(|P|, beta) / beta
  - Top-k positive neighbor ranking with deterministic overlap/ID tie-breaking
  - User-based and item-based weighted rating prediction and [1, 5] scale clipping
  - Coverage-aware MAE / RMSE / NMAE and common-pair evaluation
"""
import numpy as np
import pandas as pd

from utils import settings as S
from utils.sparse_matrix import SparseRatingMatrix


def _to_2d_array(mat) -> np.ndarray:
    if hasattr(mat, "toarray"):
        return mat.toarray()
    return np.asarray(mat, dtype=np.float64)


def prepare_candidate_views(srm: SparseRatingMatrix, cand_rows=None, measures=("RC", "MC", "PC")):
    """Pre-transpose CSR candidate blocks for repeated user-user similarity queries."""
    c_idx = np.arange(srm.m, dtype=np.int32) if cand_rows is None else np.atleast_1d(np.asarray(cand_rows, dtype=np.int32))
    full = cand_rows is None
    views = {"cand_rows": c_idx, "MT": (srm.M if full else srm.M[c_idx]).T.tocsr()}
    if "RC" in measures or "PC" in measures:
        views["RT"] = (srm.R if full else srm.R[c_idx]).T.tocsr()
        views["R2T"] = (srm.R_sq if full else srm.R_sq[c_idx]).T.tocsr()
    if "MC" in measures:
        views["CT"] = (srm.C if full else srm.C[c_idx]).T.tocsr()
        views["C2T"] = (srm.C_sq if full else srm.C_sq[c_idx]).T.tocsr()
    return views


def compute_user_similarities(
    srm: SparseRatingMatrix,
    target_rows,
    cand_rows=None,
    measures=("RC", "MC", "PC"),
    cand_views=None,
    min_overlap: int = S.MIN_OVERLAP,
):
    """Compute user-user similarity matrices (len(target_rows) x len(cand_rows)) over co-rated items.

    Undefined pairs (self-pairs, overlap < min_overlap, or zero denominator/variance) are stored as np.nan.
    """
    t_idx = np.atleast_1d(np.asarray(target_rows, dtype=np.int32))
    if cand_views is None:
        cand_views = prepare_candidate_views(srm, cand_rows, measures)
    c_idx = cand_views["cand_rows"]

    Mt = srm.M[t_idx]
    overlap = _to_2d_array(Mt @ cand_views["MT"])
    eligible = (overlap >= min_overlap) & (t_idx[:, None] != c_idx[None, :])
    result = {"n": overlap}

    with np.errstate(divide="ignore", invalid="ignore"):
        if "RC" in measures or "PC" in measures:
            Rt = srm.R[t_idx]
            R2t = srm.R_sq[t_idx]
            dot_raw = _to_2d_array(Rt @ cand_views["RT"])
            sq_u = _to_2d_array(R2t @ cand_views["MT"])
            sq_v = _to_2d_array(Mt @ cand_views["R2T"])

        if "RC" in measures:
            denom_rc = np.sqrt(sq_u * sq_v)
            rc = dot_raw / denom_rc
            rc[~eligible | (denom_rc <= S.ZERO_TOL)] = np.nan
            result["RC"] = np.where(np.isnan(rc), np.nan, np.clip(rc, -1.0, 1.0))

        if "MC" in measures:
            Ct = srm.C[t_idx]
            C2t = srm.C_sq[t_idx]
            dot_mc = _to_2d_array(Ct @ cand_views["CT"])
            var_u_mc = _to_2d_array(C2t @ cand_views["MT"])
            var_v_mc = _to_2d_array(Mt @ cand_views["C2T"])
            denom_mc = np.sqrt(var_u_mc * var_v_mc)
            mc = dot_mc / denom_mc
            mc[~eligible | (var_u_mc <= S.ZERO_TOL) | (var_v_mc <= S.ZERO_TOL)] = np.nan
            result["MC"] = np.where(np.isnan(mc), np.nan, np.clip(mc, -1.0, 1.0))

        if "PC" in measures:
            # Formal symmetric Pearson correlation over P = I_u n I_v (L05 p13, L06 p21-22)
            sum_u = _to_2d_array(Rt @ cand_views["MT"])
            sum_v = _to_2d_array(Mt @ cand_views["RT"])
            mean_v_co = np.where(overlap > 0, sum_v / overlap, np.nan)
            cov_uv = dot_raw - (sum_u * sum_v) / overlap
            var_u_pc = sq_u - (sum_u ** 2) / overlap
            var_v_pc = sq_v - (sum_v ** 2) / overlap
            pc = cov_uv / np.sqrt(var_u_pc * var_v_pc)
            pc[~eligible | (var_u_pc <= S.ZERO_TOL) | (var_v_pc <= S.ZERO_TOL)] = np.nan
            result["PC"] = np.where(np.isnan(pc), np.nan, np.clip(pc, -1.0, 1.0))
            result["PC_mean_v"] = mean_v_co

    return result


def compute_item_adjusted_cosine(
    srm: SparseRatingMatrix,
    target_cols,
    cand_cols=None,
    csc_bundle=None,
    min_overlap: int = S.MIN_OVERLAP,
):
    """Compute item-item Adjusted Cosine (L07 p5-7) centered on each user's full training mean."""
    t_cols = np.atleast_1d(np.asarray(target_cols, dtype=np.int32))
    c_cols = np.arange(srm.n, dtype=np.int32) if cand_cols is None else np.atleast_1d(np.asarray(cand_cols, dtype=np.int32))
    if csc_bundle is None:
        Cc, Mc, C2c = srm.C.tocsc(), srm.M_csc, srm.C_sq.tocsc()
    else:
        Cc, Mc, C2c = csc_bundle

    Ct, Mt, C2t = Cc[:, t_cols], Mc[:, t_cols], C2c[:, t_cols]
    Cc_sub = Cc if cand_cols is None else Cc[:, c_cols]
    Mc_sub = Mc if cand_cols is None else Mc[:, c_cols]
    C2c_sub = C2c if cand_cols is None else C2c[:, c_cols]

    common_raters = _to_2d_array(Mt.T @ Mc_sub)
    num = _to_2d_array(Ct.T @ Cc_sub)
    ss_i = _to_2d_array(C2t.T @ Mc_sub)
    ss_j = _to_2d_array(Mt.T @ C2c_sub)

    with np.errstate(divide="ignore", invalid="ignore"):
        acos = num / np.sqrt(ss_i * ss_j)

    invalid = (
        (common_raters < min_overlap)
        | (ss_i <= S.ZERO_TOL)
        | (ss_j <= S.ZERO_TOL)
        | (t_cols[:, None] == c_cols[None, :])
    )
    acos[invalid] = np.nan
    acos = np.where(np.isnan(acos), np.nan, np.clip(acos, -1.0, 1.0))
    return {"n": common_raters, "ACOS": acos}


def apply_discount(sim_arr: np.ndarray, overlap_arr: np.ndarray, beta):
    """Apply significance weighting DS = Sim * min(|P|, beta) / beta (L08 p3-5)."""
    if beta is None or str(beta) == "none":
        return sim_arr
    b_val = float(beta)
    factor = np.minimum(overlap_arr, b_val) / b_val
    return sim_arr * factor


def select_topk_neighbors(sim_1d: np.ndarray, overlap_1d: np.ndarray, k: int, entity_ids=None) -> np.ndarray:
    """Select at most k defined, strictly positive neighbors sorted by similarity, overlap, then ID/index."""
    pos = np.where(~np.isnan(sim_1d) & (sim_1d > 0.0))[0]
    if pos.size == 0:
        return pos
    tie_key = pos if entity_ids is None else np.asarray(entity_ids)[pos]
    # Deterministic tie-break: rounded float64 similarity desc, overlap desc, entity ID/index asc
    ranking = np.lexsort((tie_key, -overlap_1d[pos], -np.round(sim_1d[pos], 12)))
    return pos[ranking[: int(k)]]


def jaccard_users(srm: SparseRatingMatrix, u_row: int, v_row: int) -> float:
    """Jaccard similarity |I_u n I_v| / |I_u u I_v| between two users' rated-item sets."""
    iu = set(srm.user_slice(u_row)[0].tolist())
    iv = set(srm.user_slice(v_row)[0].tolist())
    union = len(iu | iv)
    return (len(iu & iv) / union) if union > 0 else 0.0


def predict_ub_pairs(
    srm: SparseRatingMatrix,
    eval_pairs: pd.DataFrame,
    target_row_to_idx: dict,
    sim_mat: np.ndarray,
    ov_mat: np.ndarray,
    measure: str,
    k: int,
    pc_mean_v: np.ndarray = None,
    neighbor_lists: dict = None,
    peer_mode: str = "fixed",
    clip_bounds=(S.SCALE_MIN, S.SCALE_MAX),
) -> pd.DataFrame:
    """Predict ratings for (user_id, item_id, rating) pairs using user-based CF equations (L06).

    peer_mode:
      - 'fixed': top-k positive neighbors of user u selected once, intersected with raters of item i
      - 'item_specific': top-k positive neighbors chosen among users who actually rated item i
    """
    if peer_mode not in ("fixed", "item_specific"):
        raise ValueError(f"Unsupported peer_mode={peer_mode!r}; expected 'fixed' or 'item_specific'")
    if measure not in ("RC", "MC", "PC"):
        raise ValueError(f"Unsupported user-based measure={measure!r}")

    if peer_mode == "fixed" and neighbor_lists is None:
        neighbor_lists = {
            u_row: select_topk_neighbors(sim_mat[t_pos], ov_mat[t_pos], k)
            for u_row, t_pos in target_row_to_idx.items()
        }

    preds = np.full(len(eval_pairs), np.nan, dtype=np.float64)
    contribs = np.zeros(len(eval_pairs), dtype=np.int32)

    u_col_vals = eval_pairs["user_id"].to_numpy()
    i_col_vals = eval_pairs["item_id"].to_numpy()

    # Cache raters of each requested item for fast lookup
    rater_map = {}

    for idx in range(len(eval_pairs)):
        uid = int(u_col_vals[idx])
        iid = int(i_col_vals[idx])
        u_row = srm.u_to_row.get(uid)
        i_col = srm.i_to_col.get(iid)
        if u_row is None or i_col is None or u_row not in target_row_to_idx:
            continue
        t_pos = target_row_to_idx[u_row]
        s_row = sim_mat[t_pos]

        if i_col not in rater_map:
            r_users, r_vals = srm.item_slice(i_col)
            rater_map[i_col] = (r_users, r_vals, {int(ru): rv for ru, rv in zip(r_users, r_vals)})
        r_users, r_vals, r_dict = rater_map[i_col]

        if peer_mode == "fixed":
            nbrs = neighbor_lists[u_row]
            if nbrs.size == 0:
                continue
            chosen = [int(v) for v in nbrs if int(v) in r_dict]
            if not chosen:
                continue
            v_arr = np.asarray(chosen, dtype=np.int32)
            r_vi = np.asarray([r_dict[int(v)] for v in v_arr], dtype=np.float64)
            w = s_row[v_arr]
        else:
            if r_users.size == 0:
                continue
            w_cand = s_row[r_users]
            ov_cand = ov_mat[t_pos][r_users]
            valid_pos = np.where(~np.isnan(w_cand) & (w_cand > 0.0) & (r_users != u_row))[0]
            if valid_pos.size == 0:
                continue
            ord_k = np.lexsort((r_users[valid_pos], -ov_cand[valid_pos], -np.round(w_cand[valid_pos], 12)))[: int(k)]
            pick = valid_pos[ord_k]
            v_arr = r_users[pick]
            r_vi = r_vals[pick]
            w = w_cand[pick]

        denom = float(np.sum(np.abs(w)))
        if denom <= S.ZERO_TOL:
            continue

        if measure == "RC":
            est = float(np.dot(w, r_vi) / denom)
        elif measure == "MC":
            est = float(srm.user_means[u_row] + np.dot(w, r_vi - srm.user_means[v_arr]) / denom)
        else:  # PC: offset uses neighbor's mean over items co-rated with u (L06 p23, p29)
            mv = pc_mean_v[t_pos][v_arr]
            est = float(srm.user_means[u_row] + np.dot(w, r_vi - mv) / denom)

        if clip_bounds is not None:
            est = float(np.clip(est, clip_bounds[0], clip_bounds[1]))
        preds[idx] = est
        contribs[idx] = int(v_arr.size)

    out = eval_pairs[["user_id", "item_id", "rating"]].copy()
    out["pred"] = preds
    out["n_contrib"] = contribs
    return out


def predict_ib_pairs(
    srm: SparseRatingMatrix,
    eval_pairs: pd.DataFrame,
    item_col_to_pos: dict,
    acos_mat: np.ndarray,
    ov_mat: np.ndarray,
    k: int,
    item_Lists: dict = None,
    peer_mode: str = "fixed",
    clip_bounds=(S.SCALE_MIN, S.SCALE_MAX),
) -> pd.DataFrame:
    """Predict ratings for (user_id, item_id, rating) pairs using item-based Adjusted Cosine CF (L07)."""
    if peer_mode not in ("fixed", "item_specific"):
        raise ValueError(f"Unsupported peer_mode={peer_mode!r}; expected 'fixed' or 'item_specific'")

    if peer_mode == "fixed" and item_Lists is None:
        item_Lists = {
            i_col: select_topk_neighbors(acos_mat[pos], ov_mat[pos], k)
            for i_col, pos in item_col_to_pos.items()
        }

    preds = np.full(len(eval_pairs), np.nan, dtype=np.float64)
    contribs = np.zeros(len(eval_pairs), dtype=np.int32)
    user_cache = {}

    u_col_vals = eval_pairs["user_id"].to_numpy()
    i_col_vals = eval_pairs["item_id"].to_numpy()

    for idx in range(len(eval_pairs)):
        uid = int(u_col_vals[idx])
        iid = int(i_col_vals[idx])
        u_row = srm.u_to_row.get(uid)
        i_col = srm.i_to_col.get(iid)
        if u_row is None or i_col is None or i_col not in item_col_to_pos:
            continue
        pos = item_col_to_pos[i_col]
        s_row = acos_mat[pos]

        if u_row not in user_cache:
            u_items, u_vals = srm.user_slice(u_row)
            user_cache[u_row] = (u_items, u_vals, {int(ji): rv for ji, rv in zip(u_items, u_vals)})
        u_items, u_vals, u_dict = user_cache[u_row]

        if peer_mode == "fixed":
            nbr_items = item_Lists[i_col]
            if nbr_items.size == 0:
                continue
            chosen = [
                int(j) for j in nbr_items
                if int(j) in u_dict and not np.isnan(s_row[int(j)]) and s_row[int(j)] > 0.0
            ]
            if not chosen:
                continue
            j_arr = np.asarray(chosen, dtype=np.int32)
            r_uj = np.asarray([u_dict[int(j)] for j in j_arr], dtype=np.float64)
            w = s_row[j_arr]
        else:
            if u_items.size == 0:
                continue
            w_cand = s_row[u_items]
            ov_cand = ov_mat[pos][u_items]
            valid_pos = np.where(~np.isnan(w_cand) & (w_cand > 0.0) & (u_items != i_col))[0]
            if valid_pos.size == 0:
                continue
            ord_k = np.lexsort((u_items[valid_pos], -ov_cand[valid_pos], -np.round(w_cand[valid_pos], 12)))[: int(k)]
            pick = valid_pos[ord_k]
            j_arr = u_items[pick]
            r_uj = u_vals[pick]
            w = w_cand[pick]

        denom = float(np.sum(np.abs(w)))
        if denom <= S.ZERO_TOL:
            continue
        mu_u = float(srm.user_means[u_row])
        est = float(mu_u + np.dot(w, r_uj - mu_u) / denom)
        if clip_bounds is not None:
            est = float(np.clip(est, clip_bounds[0], clip_bounds[1]))
        preds[idx] = est
        contribs[idx] = int(j_arr.size)

    out = eval_pairs[["user_id", "item_id", "rating"]].copy()
    out["pred"] = preds
    out["n_contrib"] = contribs
    return out


def score_predictions(pred_df: pd.DataFrame, label: str = None) -> dict:
    """Compute MAE, RMSE, NMAE on predicted pairs only, and report coverage separately (Spec Sec 7.4)."""
    n_req = int(len(pred_df))
    done = pred_df.dropna(subset=["pred"])
    n_pred = int(len(done))
    cov = (100.0 * n_pred / n_req) if n_req > 0 else 0.0
    if n_pred == 0:
        mae = rmse = nmae = np.nan
    else:
        err = (done["rating"].to_numpy(dtype=np.float64) - done["pred"].to_numpy(dtype=np.float64))
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        nmae = float(mae / (S.SCALE_MAX - S.SCALE_MIN))
    rec = {}
    if label is not None:
        rec["config"] = label
    rec.update({
        "n_requested": n_req,
        "n_predicted": n_pred,
        "coverage_pct": cov,
        "MAE": mae,
        "RMSE": rmse,
        "NMAE": nmae,
    })
    return rec


def score_common_subset(pred_map: dict) -> pd.DataFrame:
    """Evaluate multiple methods strictly on the intersection of test pairs predicted by ALL of them."""
    names = list(pred_map.keys())
    merged = None
    for idx, name in enumerate(names):
        df = pred_map[name][["user_id", "item_id", "rating", "pred"]].dropna(subset=["pred"]).copy()
        df = df.rename(columns={"pred": f"p_{idx}"})
        if merged is None:
            merged = df
        else:
            merged = merged.merge(df[["user_id", "item_id", f"p_{idx}"]], on=["user_id", "item_id"], how="inner")

    n_com = 0 if merged is None else int(len(merged))
    rows = []
    for idx, name in enumerate(names):
        if n_com == 0:
            mae_c = rmse_c = np.nan
        else:
            err = merged["rating"].to_numpy(dtype=np.float64) - merged[f"p_{idx}"].to_numpy(dtype=np.float64)
            mae_c = float(np.mean(np.abs(err)))
            rmse_c = float(np.sqrt(np.mean(err ** 2)))
        rows.append({"config": name, "n_common_pairs": n_com, "MAE_common": mae_c, "RMSE_common": rmse_c})
    return pd.DataFrame(rows)


def pick_validation_winner(val_df: pd.DataFrame, max_cov_drop_pp: float = 5.0):
    """Coverage-aware hyperparameter rule: keep models within 5 pp of max validation coverage, then minimize MAE."""
    max_cov = float(val_df["coverage_pct"].max())
    floor_cov = max_cov - max_cov_drop_pp
    pool = val_df[val_df["coverage_pct"] >= floor_cov - 1e-9].copy()
    pool = pool.sort_values(["MAE", "coverage_pct"], ascending=[True, False], kind="stable")
    return pool.iloc[0], floor_cov
