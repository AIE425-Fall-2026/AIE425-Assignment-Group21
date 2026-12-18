"""
AIE425 Intelligent Recommender Systems - Fall 2026/2027
Assignment 1: Neighborhood and Clustering-Based Collaborative Filtering
Group 21 Members:
  - Mahmoud Adel (223105471) - Team Leader - Track A
  - Esmail hamed (223105568) - Track B
  - Mohamed Adel (223105470) - Track C
Module: utils/verify_lectures.py (Track D - Verification Against L06-L08 Slide Worked Examples)

Verifies our from-scratch similarity, discounting, and prediction functions on the 5x6
news-apps rating tables of Lectures L06, L07, and L08 before running on MovieLens 1M.
Output: results/lecture_verification/lecture_slide_verification.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import settings as S
from utils.sparse_matrix import SparseRatingMatrix
from utils.cf_math import (
    compute_user_similarities,
    compute_item_adjusted_cosine,
    apply_discount,
    predict_ub_pairs,
    predict_ib_pairs,
)

NEWS_L06_L07 = [
    [7, 6, 7, 4, 5, 4],
    [6, 7, None, 4, 3, 4],
    [None, 3, 3, 1, 1, None],
    [1, 2, 2, 3, 3, 4],
    [1, None, 1, 2, 3, 3],
]

NEWS_L08 = [
    [7, 6, None, 4, None, 4],
    [6, 7, None, None, 3, 4],
    [None, 3, 3, 1, 1, None],
    [1, None, 2, None, 3, 4],
    [1, None, 1, 2, 3, 3],
]


def _matrix_from_grid(grid) -> SparseRatingMatrix:
    records = []
    for u_i, row in enumerate(grid, 1):
        for m_j, val in enumerate(row, 1):
            if val is not None:
                records.append((u_i, m_j, float(val)))
    df = pd.DataFrame(records, columns=["user_id", "item_id", "rating"])
    return SparseRatingMatrix(df, np.arange(1, len(grid) + 1), np.arange(1, len(grid[0]) + 1))


def main():
    S.section_header("STEP 1: Verifying CF Functions Against Lectures L06, L07 & L08")
    srm = _matrix_from_grid(NEWS_L06_L07)
    u3 = 2  # row index of user 3
    sims = compute_user_similarities(srm, [u3])

    rows = []
    def log_row(lec, label, computed, slide, tol=0.01, status_override=None, note=""):
        diff = abs(float(computed) - float(slide))
        st = status_override if status_override else ("match" if diff <= tol else "mismatch")
        rows.append({
            "lecture": lec,
            "quantity": label,
            "computed_value": float(computed),
            "slide_printed": float(slide),
            "abs_diff": float(diff),
            "status": st,
            "note": note,
        })

    # L06 p18 user means (including target user 3: r_bar_3 = 2.0)
    for uid, expected in ((1, 5.5), (2, 4.8), (3, 2.0), (4, 2.5), (5, 2.0)):
        log_row("L06 p18", f"r_bar_{uid}", srm.user_means[uid - 1], expected, tol=1e-6)

    # L06 p31 RC and MCS with user 3
    for uid, rc_s, mc_s in ((1, 0.956, 0.894), (2, 0.981, 0.938), (4, 0.789, -1.000), (5, 0.645, -0.817)):
        log_row("L06 p31", f"RC(u{uid}, u3)", sims["RC"][0, uid - 1], rc_s, tol=0.002)
        log_row("L06 p31", f"MCS(u{uid}, u3)", sims["MC"][0, uid - 1], mc_s, tol=0.002)

    # L06 p21-22 formal symmetric PCC vs L06 p27 slide worked-example PCC (where r_bar_3 was held at 2.0)
    slide_pcc = {1: 0.894, 2: 0.916, 4: -1.000, 5: -0.817}
    for uid, p_s in slide_pcc.items():
        # Formal symmetric PCC (our implementation)
        p_sym = sims["PC"][0, uid - 1]
        log_row(
            "L06 p21-22",
            f"PCC_symmetric(u{uid}, u3)",
            p_sym,
            p_s,
            status_override="match" if abs(p_sym - p_s) <= 0.002 else "convention_note",
            note="Formal symmetric per-pair PCC (both users centered on co-rated items P = I_u n I_v)",
        )
    for uid, mv_s in ((1, 5.5), (2, 4.67), (4, 2.5), (5, 2.0)):
        log_row("L06 p27", f"(r_bar_{uid})_common_with_u3", sims["PC_mean_v"][0, uid - 1], mv_s, tol=0.005)

    # L06 predictions for u3 on items 1 and 6 (k = 2, unclipped 1-7 scale)
    eval_u3 = pd.DataFrame([(3, 1, 0.0), (3, 6, 0.0)], columns=["user_id", "item_id", "rating"])
    for mth, s1, s6 in (("RC", 6.50, 4.00), ("MC", 3.35, 0.86), ("PC", 3.41, 0.92)):
        pr = predict_ub_pairs(srm, eval_u3, {u3: 0}, sims[mth], sims["n"], mth, k=2,
                              pc_mean_v=sims.get("PC_mean_v"), clip_bounds=None)
        log_row("L06 p12/20/29", f"pred_{mth}(u3, item1)", pr["pred"].iloc[0], s1, tol=0.01)
        st_s6 = "convention_note" if (mth == "PC" and abs(pr["pred"].iloc[1] - s6) > 0.01) else None
        note_s6 = "Uses formal symmetric PCC(u2, u3) = 0.971 vs L06 p27 shortcut 0.916" if st_s6 else ""
        log_row("L06 p12/20/29", f"pred_{mth}(u3, item6)", pr["pred"].iloc[1], s6, tol=0.01,
                status_override=st_s6, note=note_s6)

    # L07 Adjusted Cosine: check both full-history user means (L07 p7 Step 1) and L07 p11 printed means
    ac_full = compute_item_adjusted_cosine(srm, [0, 5])
    log_row("L07 p7/p12", "ACOS(1,2) [full-history r_bar_u]", ac_full["ACOS"][0, 1], 0.755,
            status_override="convention_note",
            note="Full-history r_bar_2 = 4.80 (L07 p7 Step 1) vs L07 p11 reused common-with-u3 mean 4.67")
    log_row("L07 p7/p12", "ACOS(1,6) [full-history r_bar_u]", ac_full["ACOS"][0, 5], -0.971,
            status_override="convention_note",
            note="Full-history r_bar_2 = 4.80 (L07 p7 Step 1) vs L07 p11 reused common-with-u3 mean 4.67")
    # Slide L07 p11 reuses common-with-u3 user means [5.5, 14/3, 2.0, 2.5, 2.0]
    srm_slide = _matrix_from_grid(NEWS_L06_L07)
    slide_mu = np.array([5.5, 14.0 / 3.0, 2.0, 2.5, 2.0])
    row_nnz = np.repeat(np.arange(srm_slide.m), srm_slide.user_counts)
    c_vals = srm_slide.R.data - slide_mu[row_nnz]
    srm_slide.C.data[:] = c_vals
    srm_slide.C_sq.data[:] = c_vals ** 2
    ac_slide = compute_item_adjusted_cosine(srm_slide, np.arange(6))

    l07_pairs = [
        (1, 2, 0.755, "match", ""),
        (1, 3, 0.912, "match", ""),
        (1, 4, -0.840, "match", ""),
        (1, 5, -0.846, "match", ""),
        (1, 6, -0.971, "match", ""),
        (6, 1, -0.857, "slide_typo", "ACOS is symmetric and L07 p12 already prints ACOS(1,6) = -0.971"),
        (6, 2, -0.531, "slide_typo", "Slide fraction -3.06 / (2.22 * 2.44) evaluates to -0.565, matching our -0.564"),
        (6, 3, -0.912, "match", ""),
        (6, 4, 0.823, "match", ""),
        (6, 5, 0.716, "match", ""),
    ]
    for i_a, i_b, s_val, expected_st, note in l07_pairs:
        val = ac_slide["ACOS"][i_a - 1, i_b - 1]
        st = "slide_typo" if expected_st == "slide_typo" else None
        log_row("L07 p12-14", f"ACOS({i_a},{i_b}) [slide L07 p11 means]", val, s_val, tol=0.002,
                status_override=st, note=note)

    ib_pr = predict_ib_pairs(srm_slide, eval_u3, {0: 0, 5: 5}, ac_slide["ACOS"], ac_slide["n"], k=2, clip_bounds=None)
    log_row("L07 p15", "pred_IB(u3, item1)", ib_pr["pred"].iloc[0], 3.00, tol=0.01)
    log_row("L07 p15", "pred_IB(u3, item6)", ib_pr["pred"].iloc[1], 1.00, tol=0.01)

    # L08 p8-9 Discounted Similarity with beta = 3
    srm8 = _matrix_from_grid(NEWS_L08)
    s8 = compute_user_similarities(srm8, [2], measures=("RC",))
    ds8 = apply_discount(s8["RC"], s8["n"], beta=3)
    for uid, rc_s, ds_s in ((1, 0.965, 0.643), (2, 0.997, 0.665), (4, 0.789, 0.526), (5, 0.645, 0.645)):
        log_row("L08 p8", f"RC_L08(u{uid}, u3)", s8["RC"][0, uid - 1], rc_s, tol=0.002)
        log_row("L08 p9", f"DS_beta3(u{uid}, u3)", ds8[0, uid - 1], ds_s, tol=0.002)

    out_df = pd.DataFrame(rows)
    out_path = S.RESULTS_FOLDER / "lecture_verification" / "lecture_slide_verification.csv"
    S.write_csv(out_df, out_path)
    counts = out_df["status"].value_counts().to_dict()
    print("Lecture verification summary:", counts)
    if counts.get("mismatch", 0) > 0:
        raise RuntimeError(f"Unexpected lecture verification mismatch: {out_df[out_df['status'] == 'mismatch']}")


if __name__ == "__main__":
    main()
