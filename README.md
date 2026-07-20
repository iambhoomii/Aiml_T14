# Task 14 – Data Cluster Parameter Preparation

## Objective
The objective of this task is to prepare data for clustering by selecting relevant features, scaling them, reducing dimensionality using PCA, and determining the optimal number of clusters using the Elbow Method and Silhouette Score.

## Dataset
- Dataset: Wine Dataset (scikit-learn)
- Samples: 178
- Features: 13 numerical features

## Tools Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

## Steps Performed

### 1. Feature Selection
All 13 numerical features from the Wine dataset were selected for clustering.

### 2. Feature Scaling
StandardScaler was used to standardize the features so that all variables contribute equally.

### 3. Dimensionality Reduction
PCA was applied to reduce the dataset from 13 dimensions to 2 principal components for visualization.

### 4. Elbow Method
The Elbow Method was used to observe the relationship between the number of clusters and inertia.

### 5. Silhouette Analysis
Silhouette Scores were calculated for k values from 2 to 10.

The highest silhouette score was obtained for:

- Best k = 3
- Silhouette Score = 0.5611

### 6. Final Clustering
K-Means clustering was performed using k = 3.

### 7. Output
The prepared dataset was saved as:

prepared_dataset.csv

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run:

```bash
python task14.py
```

## Outcome

- Feature selection completed
- Data scaling completed
- PCA completed
- Elbow Method performed
- Silhouette analysis completed
- Best cluster count selected
- Final clustered dataset generated