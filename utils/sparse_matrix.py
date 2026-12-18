"""
AIE425 Intelligent Recommender Systems - Fall 2026/2027
Assignment 1: Neighborhood and Clustering-Based Collaborative Filtering
Group 21 Members:
  - Mahmoud Adel (223105471) - Team Leader - Track A
  - Esmail hamed (223105568) - Track B
  - Mohamed Adel (223105470) - Track C
Module: utils/sparse_matrix.py (Track D - Sparse Rating Matrix & Split Loader)

Constructs CSR/CSC sparse user-item matrices from observed ratings only.
Missing entries are never stored as zero ratings; per-user full-history means
and mean-centered sparse matrices are derived exclusively from the active training split.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp

from utils import settings as S

_SPLIT_CACHE = {}


def read_split_df(split_name: str) -> pd.DataFrame:
    """Read 'train', 'test', 'subtrain', or 'valid' split from results/splits/."""
    if split_name not in _SPLIT_CACHE:
        path = S.SPLITS_FOLDER / f"{split_name}.csv.gz"
        _SPLIT_CACHE[split_name] = pd.read_csv(
            path,
            dtype={"user_id": np.int32, "item_id": np.int32, "rating": np.float64},
        )
    return _SPLIT_CACHE[split_name]


def read_target_users() -> pd.DataFrame:
    """Load the 30 stratified target users selected in Step 0."""
    return pd.read_csv(S.SPLITS_FOLDER / "target_users.csv")


def read_movies_catalog() -> pd.DataFrame:
    """Load cleaned MovieLens 1M movie metadata."""
    return pd.read_csv(S.CLEAN_MOVIES_CSV)


class SparseRatingMatrix:
    """Sparse CSR/CSC representation of a training split's user-item rating matrix.

    Attributes:
        user_ids, item_ids : sorted 1D arrays defining row and column coordinates
        u_to_row, i_to_col : dict mappings from original IDs to matrix indices
        m, n               : number of users and active items
        R                  : CSR observed ratings matrix (missing entries absent, never 0)
        M                  : CSR binary observation indicator (1 where rated)
        R_sq               : CSR squared observed ratings
        user_counts        : observed rating count per user (length m)
        item_counts        : observed rating count per item (length n)
        user_means         : full-history mean rating per user on this split
        item_means         : full-history mean rating per item on this split
        C                  : CSR user-mean-centered ratings (r_ui - r_bar_u on observed entries)
        C_sq               : CSR squared user-mean-centered ratings
        R_csc, M_csc       : CSC column views for fast per-item lookup
    """

    def __init__(self, df: pd.DataFrame, user_ids=None, item_ids=None):
        if user_ids is None:
            user_ids = np.sort(df["user_id"].unique())
        if item_ids is None:
            item_ids = np.sort(df["item_id"].unique())
        self.user_ids = np.asarray(user_ids, dtype=np.int32)
        self.item_ids = np.asarray(item_ids, dtype=np.int32)
        self.m = int(len(self.user_ids))
        self.n = int(len(self.item_ids))
        self.u_to_row = {int(u): idx for idx, u in enumerate(self.user_ids)}
        self.i_to_col = {int(i): idx for idx, i in enumerate(self.item_ids)}

        rows = df["user_id"].map(self.u_to_row).to_numpy(dtype=np.int32)
        cols = df["item_id"].map(self.i_to_col).to_numpy(dtype=np.int32)
        vals = df["rating"].to_numpy(dtype=np.float64)

        self.R = sp.csr_matrix((vals, (rows, cols)), shape=(self.m, self.n), dtype=np.float64)
        self.R.sum_duplicates()
        self.R.sort_indices()

        ones = np.ones_like(self.R.data, dtype=np.float64)
        self.M = sp.csr_matrix((ones, self.R.indices.copy(), self.R.indptr.copy()), shape=(self.m, self.n))
        self.R_sq = sp.csr_matrix((self.R.data ** 2, self.R.indices.copy(), self.R.indptr.copy()), shape=(self.m, self.n))

        self.user_counts = np.diff(self.R.indptr).astype(np.int32)
        row_sums = np.asarray(self.R.sum(axis=1)).ravel()
        self.user_means = np.where(self.user_counts > 0, row_sums / np.maximum(self.user_counts, 1), np.nan)

        self.R_csc = self.R.tocsc()
        self.M_csc = self.M.tocsc()
        self.item_counts = np.diff(self.R_csc.indptr).astype(np.int32)
        col_sums = np.asarray(self.R_csc.sum(axis=0)).ravel()
        self.item_means = np.where(self.item_counts > 0, col_sums / np.maximum(self.item_counts, 1), np.nan)

        row_for_nnz = np.repeat(np.arange(self.m, dtype=np.int32), self.user_counts)
        centered_vals = self.R.data - self.user_means[row_for_nnz]
        self.C = sp.csr_matrix((centered_vals, self.R.indices.copy(), self.R.indptr.copy()), shape=(self.m, self.n))
        self.C_sq = sp.csr_matrix((centered_vals ** 2, self.R.indices.copy(), self.R.indptr.copy()), shape=(self.m, self.n))

    def user_slice(self, row_idx: int):
        """Return (item_col_indices, ratings) observed for user row_idx."""
        a, b = self.R.indptr[row_idx], self.R.indptr[row_idx + 1]
        return self.R.indices[a:b], self.R.data[a:b]

    def item_slice(self, col_idx: int):
        """Return (user_row_indices, ratings) observed for item col_idx."""
        a, b = self.R_csc.indptr[col_idx], self.R_csc.indptr[col_idx + 1]
        return self.R_csc.indices[a:b], self.R_csc.data[a:b]


def build_split_matrix(train_split: str) -> SparseRatingMatrix:
    """Build a SparseRatingMatrix over the canonical user/item universe of the full training set."""
    base_train = read_split_df("train")
    u_all = np.sort(base_train["user_id"].unique())
    i_all = np.sort(base_train["item_id"].unique())
    df = base_train if train_split == "train" else read_split_df(train_split)
    return SparseRatingMatrix(df, u_all, i_all)
