App User Behavior Segmentation (Unsupervised ML)
📌 Project Overview

This project applies unsupervised machine learning to segment mobile app users based on their behavioral and engagement patterns. The goal is to identify meaningful user segments that can support targeted marketing, retention strategies, personalization, and product optimization without relying on labeled outcomes.

The pipeline follows an industry-style workflow: data understanding, cleaning, exploratory analysis, feature scaling, clustering with K-Means, cluster profiling, and business action mapping.

🎯 Objectives

Group users into behavioral segments based on engagement patterns

Identify relative engagement tiers (soft segmentation)

Provide actionable insights for marketing, retention, and product teams

Build a scalable, reproducible ML pipeline suitable for real-world use

🧰 Tech Stack

Python

Pandas, NumPy – data processing

Scikit-learn – StandardScaler, PCA, K-Means, Silhouette

Matplotlib, Seaborn – visualization

Joblib – model persistence

Jupyter Notebook – experimentation

🧪 Methodology

Data Understanding

Schema inspection, missing values, distributions, correlations

Data Cleaning

Dropped identifiers/metadata, imputed missing values, conservative outlier capping

EDA

Distribution analysis, boxplots, correlation heatmaps

Feature Selection & Scaling

Behavioral numerical features selected

StandardScaler applied for distance-based clustering

PCA (Visualization Only)

Used for dimensionality analysis and 2D visualization (not for training)

Clustering (K-Means)

K selected using Elbow + Silhouette (trade-off between metrics and interpretability)

Cluster Profiling

Cluster-wise averages on original feature scale

Business Mapping

Each segment mapped to actionable strategies (loyalty, retention, re-engagement)

📊 Key Results

Segmented 50,000 users into 4 soft behavioral clusters using K-Means.

Cluster sizes are balanced; no cluster dominates the population.

Silhouette scores are low and PCA projections overlap, indicating that user behavior forms a continuum rather than sharply separable groups.

Clusters are therefore interpreted as relative engagement tiers (soft segmentation), suitable for prioritization and targeted actions.

🧠 Cluster Interpretation (Soft Segments)

Higher Engagement (relative) – candidates for loyalty programs and premium upsell

Moderate Engagement – nudges and feature recommendations

Lower Engagement / At-Risk (relative) – retention offers and onboarding improvements

Occasional / Mixed Engagement – re-engagement campaigns and reminders

Note: Cluster labels are relative tiers derived from behavioral metrics; boundaries are soft due to overlapping user behavior patterns.

⚠️ Limitations

Clusters show overlap (low silhouette, overlapping PCA), indicating soft segmentation rather than strict classes.

PCA is used only for visualization, not to improve clustering performance.

Dataset characteristics lead to subtle differences between clusters; real-world data with richer signals may yield stronger separation.

🚀 How to Run
pip install -r requirements.txt


Run notebooks in order:

01_data_understanding.ipynb

02_data_cleaning.ipynb

03_eda.ipynb

04_feature_scaling_and_pca.ipynb

05_kmeans_modeling.ipynb

06_cluster_profiling_and_business_mapping.ipynb

Trained artifacts (StandardScaler, K-Means) can be persisted locally using Joblib for reproducibility and future inference.

📁 Repository Structure
.
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_eda.ipynb
│   ├── 04_feature_scaling_and_pca.ipynb
│   ├── 05_kmeans_modeling.ipynb
│   └── 06_cluster_profiling_and_business_mapping.ipynb
├── models/              # (local only; ignored in git)
├── data/                # (local only; ignored in git)
├── requirements.txt
├── .gitignore
└── README.md

🔮 Future Work

Compare with GMM / DBSCAN for robustness

Add cluster stability analysis across random seeds

Build a Streamlit dashboard for interactive cluster exploration

Monitor cluster drift over time in a production setting
