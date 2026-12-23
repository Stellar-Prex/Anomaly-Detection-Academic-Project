<h1 align="center">Team Analytics Avengers</h1>

# Identifying Outlier Reviewers on TripAdvisor: Unsupervised Anomaly Detection

> **Recommended GitHub Repository Name:** `Anomaly_Detection_TripAdvisor_Outliers_TMP`

## Brief Problem Statement
Online travel platforms depend on authentic user-generated reviews to maintain consumer trust and fair venue rankings. However, a small subset of accounts exhibit non-standard rating behaviors—such as coordinated spam, extreme category bias, or promotional inflation—that distort platform credibility. Because labeled ground-truth fraud data is rarely available at scale, this project applies **unsupervised anomaly detection** to 4-dimensional category rating averages across **980 TripAdvisor users** (`avg_museum_rating`, `avg_park_rating`, `avg_restaurant_rating`, `avg_nightlife_rating`).

We implement and benchmark two complementary unsupervised paradigms:
1. **Isolation Forest** (`Isolation_Forest_Anomaly_Detection.ipynb`): An ensemble tree-based isolation model (`n_estimators=200`, `contamination=0.02`) that flags anomalies requiring fewer random recursive splits.
2. **DBSCAN** (`DBSCAN_Anomaly_Detection.ipynb`): A density-based spatial clustering algorithm (`eps=1.3`, `min_samples=8`, tuned via the $k$-distance elbow method on `StandardScaler`-normalized features) that isolates sparse points as noise (`-1`).

Both models are projected into 2D **PCA** space for visual inspection and cross-evaluated to establish a tiered, risk-scored moderation framework.

## Repository Contents
| Artifact | Description |
| :--- | :--- |
| [Isolation_Forest_Anomaly_Detection.ipynb](Isolation_Forest_Anomaly_Detection.ipynb) | End-to-end EDA, scaling, Isolation Forest modeling, contamination sensitivity, PCA visualization, and outlier profiling. |
| [DBSCAN_Anomaly_Detection.ipynb](DBSCAN_Anomaly_Detection.ipynb) | Feature scaling, $k$-distance hyperparameter tuning, DBSCAN clustering/noise extraction, PCA projection, and cross-model comparison. |
| [tripadvisor_user_ratings.csv](tripadvisor_user_ratings.csv) | Original dataset of 980 TripAdvisor user rating profiles (5 columns, 0 missing values). |
| `README.md` | Project overview, findings summary, and reproduction instructions. |

## Tech Stack
- **Language:** Python 3.12
- **Data Manipulation:** `pandas`, `numpy`
- **Visualization:** `matplotlib`, `seaborn`
- **Machine Learning & Preprocessing:** `scikit-learn` (`StandardScaler`, `IsolationForest`, `DBSCAN`, `NearestNeighbors`, `PCA`)
- **Environment:** Jupyter Notebook

## Summary of Findings
- **Clean Baseline with Hidden Duplicates:** The dataset comprises **980 users** with **zero missing values** and **zero full-row duplicates**, though **39 user profiles** share identical 4-category rating vectors across distinct `user_id`s—a potential indicator of coordinated or bot-like activity.
- **Tight Nightlife Baseline Exposes Extremists:** Mainstream users average `1.89` (museum), `2.35` (park), `2.01` (restaurant), and `1.53` (nightlife). `avg_nightlife_rating` has the narrowest spread (`std = 0.28`, IQR `1.41–1.58`), making elevated nightlife scores (`2.55–4.44`) the strongest single-feature anomaly signal.
- **Isolation Forest Results (`contamination=0.02`):** Flags **20 outlier users (2.04%)**, whose mean nightlife rating (`2.84`) is nearly double the normal baseline (`1.51`). At `contamination=0.01`, all **10** flagged users are also independently confirmed by DBSCAN.
- **DBSCAN Results (`eps=1.3, min_samples=8`):** Groups **948 users (96.73%)** into one cohesive mainstream cluster and isolates **32 users (3.27%)** as density noise (`-1`).
- **Strong Cross-Model Consensus:** **19 of the 20** Isolation Forest outliers (**95.0%**) overlap with DBSCAN's 32 noise points (overall **57.6% Jaccard similarity** across 33 unique flagged users), forming a high-confidence **Tier-1 moderation core**.
- **Four Distinct Outlier Archetypes:**
  1. **Nightlife & Park Extremists** (e.g., `User 602`, `User 275`, `User 729`, `User 904`)
  2. **Museum-Skewed / Hyper-Niche Reviewers** (e.g., `User 323` at `4.22`, `User 502` at `3.72`)
  3. **Multi-Category Inflators** (e.g., `User 667`, `User 248`)
  4. **Single-Category Spikes** (e.g., `User 916` restaurant `4.62`, `User 813` park `4.64`)

## How to Reproduce
1. Clone the repository and ensure Python 3.10+ is installed with `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, and `jupyter`.
2. Open and run `Isolation_Forest_Anomaly_Detection.ipynb` and `DBSCAN_Anomaly_Detection.ipynb` in order. Both notebooks read directly from `tripadvisor_user_ratings.csv` in the repository root.
