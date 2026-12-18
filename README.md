<p align="center"><img src="report/assets/galala_university_logo.png" alt="Galala University" width="400"></p>

# AIE425 – Assignment 1: Neighborhood CF & Clustering in CF (Group 21 – MovieLens 1M)

**Course:** AIE425 Intelligent Recommender Systems, Fall Semester 26/27 — **Instructor:** Dr. Samy Ghoniemy

| Student ID | Full Name | Track | Assigned Responsibilities |
|---|---|---|---|
| 223105471 | Mahmoud Adel (Team Leader) | A | Section 1 Part 1; Section 3 Part 3 |
| 223105568 | Esmail hamed | B | Section 1 Part 2; Section 3 Part 2 |
| 223105470 | Mohamed Adel | C | Section 2 Part 1; Section 3 Part 1 |
| — | Whole Group | D | Section 2 Part 2; Section 3 Part 4; integration, report formatting, QA, upload |

---

## 1. Dataset Overview & Terms of Use

* **Dataset:** **MovieLens 1M** (Permitted Source #1 — GroupLens Research, University of Minnesota)
* **Official Download Link:** https://grouplens.org/datasets/movielens/1m/ (`ml-1m.zip`)
* **Complete Dataset Used (No Sampling):**

| Property | Complete MovieLens 1M (Cleaned) | Brief Minimum |
|---|---|---|
| Active Users ($m$) | **6,040** (IDs 1–6,040; every user has $\ge 20$ ratings) | 1,000 |
| Active Rated Movies ($n$) | **3,706** (`movies.dat` lists 3,883 catalog entries; 177 have 0 ratings) | 500 |
| Observed Ratings ($N_r$) | **1,000,209** (explicit integer ratings $1, 2, 3, 4, 5$) | 100,000 |
| Active Matrix Density / Sparsity | **4.468 % / 95.532 %** (full 3,883-movie catalog: 4.265 % / 95.735 %) | Sparse with missing entries |

* **Terms of Use & Attribution:** MovieLens 1M is distributed by GroupLens Research under the terms in `dataset/README`, including research use with attribution to Harper & Konstan (2015), *ACM TiiS* 5(4):19, and restrictions on redistribution without separate permission. The official download is https://grouplens.org/datasets/movielens/1m/; use the source link for independent acquisition. No redistribution rights are asserted by this project.

---

## 2. Experimental Protocol & Preprocessing

* **Validation & Deduplication (`dataset/prepare_dataset.py`):** Checks non-null fields, positive integer IDs, catalog membership, and integer ratings in $[1, 5]$ (`0` invalid records removed). Audits duplicates on `(user_id, item_id)` sorted chronologically by Unix `timestamp` so the latest rating wins on conflict (`0` duplicates found; logged in `results/splits/duplicate_audit.csv`). Extracts release years and genre counts into `dataset/movies_clean.csv` (`0` missing cells).
* **Representation-Preserving 80/20 Splits (`seed = 425`):**
  * `train` (`800,167` ratings, `80.000%`) / `test` (`200,042` ratings, `20.000%`): 28 rare-movie test draws that would leave a movie unrepresented in training are swapped with eligible multi-rating observations so **100% of test users and 100% of test movies appear in training** while preserving an exact 80/20 ratio.
  * `subtrain` (`640,134` ratings, `80.000%` of train) / `valid` (`160,033` ratings, `20.000%` of train): constructed with the same representation-preserving guarantee (`36` swaps) for leak-free hyperparameter and architecture selection.
* **Target Users:** `30` activity-stratified target users (`10` low, `10` medium, `10` high training activity, seed `425`), each with $\ge 20$ training ratings and $\ge 10$ eligible test ratings (`1,254` fixed test pairs; `936` validation pairs).

---

## 3. How to Run in Visual Studio Code

1. Open the `AIE425-Assignment-Group21` folder in **Visual Studio Code** (Python 3.12.16 used for the recorded experiments; use a Python 3.12 environment).
2. Install dependencies in the VS Code terminal:
   ```bash
   python -m pip install -r requirements.txt
   ```
3. Run the following Python files in the listed order from the project root. Each is a standalone script with relative file paths; later scripts use the saved outputs of the earlier scripts. The order follows the assignment's sequential experimental requirements. The directory layout follows Section 10 of the assignment brief.

   ```bash
   python dataset/prepare_dataset.py
   python utils/verify_lectures.py
   python section1_statistical_analysis/part1_rating_distribution.py
   python section1_statistical_analysis/part2_corating_reliability.py
   python section2_neighborhood_cf/user_based/cs1_ranking_reversal.py
   python section2_neighborhood_cf/significance_weighting/cs2_user_discounting.py
   python section2_neighborhood_cf/user_based/cs3_neighborhood_k.py
   python section2_neighborhood_cf/item_based/cs1_item_adjusted_cosine.py
   python section2_neighborhood_cf/significance_weighting/cs2_item_discounting.py
   python section2_neighborhood_cf/section2_consolidated.py
   python section3_clustering_cf/kmeans/kmeans_cf_experiment.py
   python section3_clustering_cf/neighbor_preservation/missing_neighbor_study.py
   python section3_clustering_cf/complexity/complexity_study.py
   python section3_clustering_cf/final_engineering_decision.py
   ```

   If using a virtual environment, select its Python interpreter in VS Code before running the commands.

| Step | Script | Required Deliverable |
|---|---|---|
| 0 | `dataset/prepare_dataset.py` | Cleaning, CSR matrix, 80/20 splits, 30 target users (19 automated checks) |
| 1 | `utils/verify_lectures.py` | Verification of our functions against L06–L08 slide worked examples |
| 2 | `section1_statistical_analysis/part1_rating_distribution.py` | **R1** — Dataset profile, rating distribution, popularity & rater habits |
| 3 | `section1_statistical_analysis/part2_corating_reliability.py` | **R2** — Co-rating overlap, Jaccard vs. cosine, 5 counterexamples |
| 4 | `section2_neighborhood_cf/user_based/cs1_ranking_reversal.py` | **R3** — User-based RC, MC, symmetric PC & ranking reversals |
| 5 | `section2_neighborhood_cf/significance_weighting/cs2_user_discounting.py` | **R4** — User-based significance weighting ($\beta \in \{5,10,20,40\}$) |
| 6 | `section2_neighborhood_cf/user_based/cs3_neighborhood_k.py` | **R3 ($k$)** — Neighborhood size $k \in \{5,10,20,40\}$ & per-user errors |
| 7 | `section2_neighborhood_cf/item_based/cs1_item_adjusted_cosine.py` | **R5** — Item-item Adjusted Cosine, 20 target items & UB/IB disagreements |
| 8 | `section2_neighborhood_cf/significance_weighting/cs2_item_discounting.py` | **R4 / R5** — Complete item common-rater counts, item-based significance weighting & popularity tertiles |
| 9 | `section2_neighborhood_cf/section2_consolidated.py` | Section 2 consolidated comparison, split stability & failure analysis |
| 10 | `section3_clustering_cf/kmeans/kmeans_cf_experiment.py` | **R6** — From-scratch K-means, exact silhouette, elbow & cluster CF |
| 11 | `section3_clustering_cf/neighbor_preservation/missing_neighbor_study.py` | **R7** — $NP@10(u)$, 5 lowest-NP users & boundary relaxation |
| 12 | `section3_clustering_cf/complexity/complexity_study.py` | **R8** — Theoretical pair counts, stage-separated timings & dense memory |
| 13 | `section3_clustering_cf/final_engineering_decision.py` | **R9, R10** & `results/confidence_record.json` (2,000-draw bootstrap CIs) |

4. Open the submitted report in `report/` to review the documented experimental results. Generated numerical results and figures are saved in `results/`.

---

## 4. Mathematical Implementation Notes

* All core algorithms — Raw Cosine (`RC`), Mean-Centered Cosine (`MC`), formal symmetric per-pair Pearson Correlation (`PC`, centering both users on their co-rated items $P = I_u \cap I_v$ per L05 p13 and L06 p21–22, with the neighbor's co-rated mean in the PCC prediction offset per L06 p23, p29), Item-Item Adjusted Cosine (`ACOS` and user-mean-centered item-based prediction per L07 p3, p5–7, p15), Discounted Similarity $DS = Sim \times \min(|P|, \beta)/\beta$ (L08), weighted predictions with $[1, 5]$ clipping, `MAE`/`RMSE`/`NMAE`/`Coverage` (L09), population Z-score standardization, `k-means++` K-means (`10` restarts), exact full-dataset silhouette, and chord-distance elbow — are implemented from scratch in `utils/`.
* Missing ratings are absent from CSR storage (never treated as `0`); undefined similarities (`|P| < 2`, zero variance/norm, self-pairs) remain `NaN` and never enter neighbor selection or prediction.

---

## 5. Summary of Final Test Results (`1,254` fixed test pairs; `1,000` common predicted pairs)

| Candidate Architecture | Coverage | MAE | RMSE | MAE (common) | Online Comps (30 reqs) | Dense Memory |
|---|---|---|---|---|---|---|
| Global user-based CF (`MC, beta=40, k=40`) | 92.11 % | 0.792 | 1.006 | 0.778 | 181,170 | 291.85 MB (0.292 GB) |
| Global item-based CF (`ACOS, beta=40, k=40`) | 92.42 % | 0.789 | 1.012 | 0.775 | 3,171,480 | 109.88 MB (0.110 GB) |
| Strict clustering user CF (`MC, K=15`) | 93.78 % | 0.795 | 1.013 | 0.767 | 12,845 | 21.47 MB (0.021 GB) |
| **Boundary-relaxed clustering user CF (`MC, K=15, L=1, R=20`) — Recommended** | **95.06 %** | **0.785** | **0.992** | **0.767** | **25,483** | **60.11 MB (0.060 GB)** |

**Architecture decision (on-demand serving):** Final architecture selection is conditional on four fixed-neighborhood configurations. Using validation only, retain models within 5 percentage points of maximum coverage (89.34% floor) and within 0.01 MAE of the best eligible model (0.8376 ceiling); minimize the 30-request comparison count among those models. Boundary-relaxed CF requires 26,722 validation comparisons vs. 181,170 (global user) and 2,656,485 (global item); strict clustering fails the MAE band. The 0.01 tolerance is a practical engineering threshold introduced during review, not a preregistered or statistical-equivalence criterion. Global item CF actually has higher validation coverage (94.34% vs. 91.77%); the coverage constraint, not a 0.0004 MAE difference, makes lower cost decisive. On test, 25,483 vs. 181,170 comparisons is an 85.9% reduction, not an elapsed-time improvement. Paired MAE-difference intervals on common pairs include zero, so accuracy superiority is not established.

**Item-specific sensitivity:** MC, beta=40, k=40 obtains 100% test coverage and MAE 0.758 when selecting neighbors among raters of each item, rather than intersecting fixed user lists. This result is a test-only diagnostic without matched validation or end-to-end cost evidence and is not eligible for architecture selection. It warrants a separate validation and serving-cost study; it is not claimed to be worse than the recommended model.

**Environment:** Python 3.12.16, `numpy 2.3.5`, `pandas 2.2.3`, `scipy 1.17.0`, `matplotlib 3.10.8` (recorded with MD5 checksums in `results/confidence_record.json`).


## 6. Reproducibility and submission

For timing reproducibility, the recorded experiments used `OPENBLAS_NUM_THREADS=2`, `OMP_NUM_THREADS=2` and `MKL_NUM_THREADS=2`. The generated experimental outputs, confidence record and all intermediate results are under `results/`.

The full item-pair common-rater matrix, with its item-ID mapping, is generated by the item-based significance-weighting script (Step 8) and saved at `results/section2/significance_weighting/item/all_item_common_raters.npz`.

The final report is provided as PDF, with an editable Word copy. The experimental scripts in Section 3 reproduce the numerical results and figures independently.

Canvas archive: `AIE425_Assignment_Group21.zip`. Repository name: `AIE425-Assignment-Group21`.
