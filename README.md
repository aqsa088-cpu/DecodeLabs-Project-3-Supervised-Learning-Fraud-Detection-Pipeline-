# Task 3 — Unsupervised Learning: Customer Segmentation

## Project Overview

This project applies **unsupervised machine learning** to segment mall customers into distinct groups based on their demographics and spending behavior. Using **K-Means clustering** combined with **PCA (Principal Component Analysis)** for dimensionality reduction, the pipeline identifies meaningful customer profiles that can drive targeted marketing strategies.

---

## Dataset

**File:** `Mall_Customers.csv`  
**Size:** 200 rows × 5 columns  

### Features

| Column | Type | Description |
|--------|------|-------------|
| `CustomerID` | int | Unique customer identifier (dropped before modeling) |
| `Genre` | Categorical | Customer gender (Male / Female) |
| `Age` | int | Customer age |
| `Annual Income (k$)` | int | Annual income in thousands of dollars |
| `Spending Score (1-100)` | int | Mall-assigned spending score (1 = low, 100 = high) |

---

## Pipeline Steps

### 1. Data Loading & Exploration
- Loads `Mall_Customers.csv` into a pandas DataFrame
- Displays the first 5 rows and schema info

### 2. Preprocessing
- **Drops** `CustomerID` (non-informative identifier)
- **One-Hot Encodes** `Genre` → `Genre_Male` binary column (`drop_first=True` to avoid multicollinearity)
- **Standardizes** all features using `StandardScaler` (zero mean, unit variance) — required before PCA and K-Means

### 3. Dimensionality Reduction — PCA
- Reduces the 4 processed features down to **2 principal components**
- PCA enables 2D visualization of clusters and removes noise
- Explained variance ratio printed for both components

### 4. Optimal K Selection

Two methods used in parallel to find the best number of clusters:

**Elbow Method**
- Runs K-Means for K = 1 to 10
- Plots inertia (within-cluster sum of squares) vs. K
- Looks for the "elbow" bend where adding more clusters yields diminishing returns

**Silhouette Score Method**
- Runs K-Means for K = 2 to 10
- Plots silhouette score (cluster cohesion vs. separation) vs. K
- Higher score = better-defined clusters

**Chosen K: 4** — based on both the elbow and silhouette analysis

### 5. K-Means Clustering (K=4)
- Fits final K-Means model with `n_clusters=4`, `random_state=42`, `n_init=10`
- Assigns cluster labels to every customer
- Cluster labels added to both the PCA DataFrame and original DataFrame

### 6. Cluster Visualization & Profiling
- **2D scatter plot** of PCA components colored by cluster with centroids marked
- **Cluster distribution** (count per cluster)
- **Mean feature values per cluster** on original (un-scaled) features for interpretability

---

## Cluster Profiles (Results)

| Cluster | Size | Avg Age | Avg Income (k$) | Avg Spending Score | Majority Gender |
|---------|------|---------|-----------------|-------------------|-----------------|
| **0** | 34 | 29.9 | 81.5 | 73.9 | Male (~82%) |
| **1** | 51 | 47.6 | 74.6 | 30.9 | Male (~82%) |
| **2** | 54 | 49.2 | 46.2 | 34.0 | Female (~87%) |
| **3** | 61 | 27.3 | 49.8 | 67.5 | Female (~82%) |

### Segment Interpretations

| Cluster | Profile | Marketing Insight |
|---------|---------|-------------------|
| **0** — High Value Males | Young, high income, high spenders | Prime target for premium & luxury offerings |
| **1** — Cautious High Earners | Middle-aged, high income, low spenders | Opportunity: incentivize spending with loyalty rewards |
| **2** — Budget Females | Older, moderate income, low spenders | Value-focused campaigns and discounts |
| **3** — Enthusiastic Young Females | Young, moderate income, high spenders | Trend-driven promotions, social media targeting |

---

## Libraries & Key Skills

| Library | Usage |
|---|---|
| `pandas` | Data loading and manipulation |
| `numpy` | Numerical operations |
| `scikit-learn` | StandardScaler, PCA, KMeans, silhouette_score |
| `matplotlib` | Elbow curve, silhouette plot, cluster scatter plot |
| `seaborn` | Styling and enhanced visualizations |

**Key Skills:** Unsupervised learning, K-Means clustering, PCA dimensionality reduction, optimal K selection (Elbow + Silhouette), customer segmentation, data visualization

---

## How to Run

1. Upload `Mall_Customers.csv` to `/content/` in Google Colab
2. Open `task_3_Customer_Segemntation.ipynb` in Google Colab
3. Run all cells (`Runtime → Run all`)
4. Review the Elbow and Silhouette plots to validate K=4
5. Inspect the final cluster scatter plot and per-cluster mean statistics
