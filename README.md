# Group the TV Shows for a Streaming Catalogue

An unsupervised machine learning project that segments **2,408 Netflix TV shows** into natural catalogue groups using only numerical metadata—without labels or genre tags during clustering—and compares **K-Means** against **Ward Hierarchical Clustering**.

---

## Project Overview

Given a public snapshot of 7,787 streaming titles (`netflix_titles.csv`), this analysis filters to TV shows (**2,410** titles, **2,408** kept after removing 2 shows with missing age ratings) and builds five numerical features:

- `seasons` — Number of seasons extracted from duration (median: `1.0`, max: `16.0`)
- `release_year` — Original release year (`1925`–`2021`)
- `maturity` — Ordinal age-rating level (`0` = Kids, `1` = Parental Guidance, `2` = Teens, `3` = Adults)
- `n_genres` — Count of genre tags per show
- `n_countries` — Count of production countries per show (missing counted as `1`)

All models are reproducible (`random_state=42`, `n_init=10`, `linkage="ward"`), with groups numbered from largest (`0`) to smallest.

---

## Workflow & Key Results

### 1. Feature Preparation & Scaling
- Unscaled K-Means (`k=4`) produces group sizes `[1785, 518, 95, 10]` dominated almost entirely by `release_year`.
- Applying `StandardScaler` sets all five feature means to `0` and standard deviations to `1`, allowing balanced multi-feature clustering.

### 2. K-Means Clustering (`k = 5`)
- **Elbow Inertia (`k = 1` to `8`):** `12,040 → 9,427 → 7,980 → 6,553 → 5,586 → 4,679 → 4,260 → 3,936`
- **`k = 5`** was selected to capture over half the total inertia reduction while yielding five interpretable catalogue segments (`Kids' TV` tag checked only after clustering):

| Group | Segment Name | Shows | Avg Seasons | Avg Year | Maturity | Genres | Countries | Kids' TV % |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | Recent Multi-Genre Teen & Adult Short Series | 1,060 | 1.3 | 2016.9 | 2.4 | 3.0 | 1.1 | 1.3% |
| **1** | Recent Focused-Genre Mature Short Series | 603 | 1.5 | 2016.8 | 2.6 | 1.7 | 1.0 | 0.0% |
| **2** | Kids & Family Short Series | 530 | 1.7 | 2016.0 | 0.3 | 1.6 | 1.1 | 66.4% |
| **3** | Long-Running Multi-Season Series | 149 | 6.5 | 2010.1 | 2.0 | 2.2 | 1.1 | 8.7% |
| **4** | International Co-Productions | 66 | 2.0 | 2013.9 | 1.2 | 2.0 | 3.5 | 51.5% |

### 3. Hierarchical Clustering (Ward Linkage) & Cross-Check
- **40-show sample dendrogram:** Final join height = `9.38`; sample cut sizes (`k=5`) = `[19, 10, 5, 5, 1]`.
- **Full dataset Ward sizes:** `[1167, 585, 424, 167, 65]`.
- **Method Agreement:** Strongest alignment on **Group 4** (`65/66` shows matched, 98.5%) and **Group 0** (`1,042/1,060`); widest boundary shift on **Group 2** (`414/530` retained, with 116 family/TV-PG titles reassigned across other Ward clusters).

### 4. Feature Sensitivity & Catalogue Recommendation
- Removing `n_countries` changes K-Means sizes from `[1060, 603, 530, 149, 66]` to `[1080, 602, 536, 133, 57]`, dispersing international co-productions and forming a 57-show classic-era cluster instead.
- These exploratory groups are useful for catalogue operations (e.g., seeding a binge-worthy multi-season row from Group 3 or auditing family content via Group 2), but cannot reflect subscriber viewing behaviour because the dataset contains catalogue metadata only.

---

## Repository Contents

- `Group_TV_Shows_Streaming_Catalogue.ipynb` — Complete notebook with all cells executed top-to-bottom, outputs, Elbow curve, Ward dendrogram, `results_1`–`results_4`, and written analysis.
- `netflix_titles.csv` — Public streaming catalogue snapshot dataset.

## Tech Stack & How to Run

- **Tools:** Python, Pandas, NumPy, scikit-learn, SciPy, Matplotlib
- **Run in Colab / Jupyter:** Open `Group_TV_Shows_Streaming_Catalogue.ipynb` in Google Colab or Jupyter Notebook with `netflix_titles.csv` in the working directory and run all cells top-to-bottom.
