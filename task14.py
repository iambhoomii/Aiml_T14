import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# -------------------------------
# Reproducibility
# -------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# -------------------------------
# Load Dataset
# -------------------------------
wine = load_wine()

df = pd.DataFrame(
    wine.data,
    columns=wine.feature_names
)

print("Dataset Loaded Successfully!\n")
print(df.head())

# -------------------------------
# Feature Selection
# -------------------------------
selected_features = df.columns.tolist()

print("\nSelected Features:")
print(selected_features)

# -------------------------------
# Feature Scaling
# -------------------------------
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df)

print("\nFeature Scaling Completed!")

print("\nFirst 5 rows of Scaled Data:")
print(pd.DataFrame(scaled_data, columns=df.columns).head())

# -------------------------------
# PCA
# -------------------------------
pca = PCA(n_components=2, random_state=SEED)
reduced_data = pca.fit_transform(scaled_data)

print("\nPCA Completed!")

print("\nShape before PCA:", scaled_data.shape)
print("Shape after PCA :", reduced_data.shape)

print("\nExplained Variance Ratio:")
print(pca.explained_variance_ratio_)

# -------------------------------
# Elbow Method
# -------------------------------
print("\nStarting Elbow Method...")

inertia = []
k_values = range(2, 11)

for k in k_values:
    print(f"Testing k = {k}")

    model = KMeans(
        n_clusters=k,
        random_state=SEED,
        n_init=10
    )

    model.fit(reduced_data)
    inertia.append(model.inertia_)

print("Elbow Method Completed!")

plt.figure(figsize=(7,5))
plt.plot(k_values, inertia, marker="o")
plt.title("Elbow Method")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Inertia")
plt.grid(True)

plt.savefig("elbow_method.png")
plt.show(block=False)
plt.pause(2)
plt.close()

# -------------------------------
# Silhouette Score
# -------------------------------
print("\nSilhouette Scores")

scores = []

for k in k_values:

    model = KMeans(
        n_clusters=k,
        random_state=SEED,
        n_init=10
    )

    labels = model.fit_predict(reduced_data)

    score = silhouette_score(reduced_data, labels)

    scores.append(score)

    print(f"k = {k} | Silhouette Score = {score:.4f}")

# -------------------------------
# Select Best k
# -------------------------------
best_k = k_values[np.argmax(scores)]

print("\nBest k selected:", best_k)

# -------------------------------
# Final Model
# -------------------------------
final_model = KMeans(
    n_clusters=best_k,
    random_state=SEED,
    n_init=10
)

labels = final_model.fit_predict(reduced_data)

print("\nFinal K-Means model trained successfully!")

# -------------------------------
# Cluster Visualization
# -------------------------------
plt.figure(figsize=(8,6))

plt.scatter(
    reduced_data[:,0],
    reduced_data[:,1],
    c=labels,
    cmap="viridis"
)

plt.title(f"K-Means Clustering (k={best_k})")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.savefig("cluster_visualization.png")
plt.show(block=False)
plt.pause(2)
plt.close()

# -------------------------------
# Cluster Centers
# -------------------------------
print("\nCluster Centers:")
print(final_model.cluster_centers_)

# -------------------------------
# Save Prepared Dataset
# -------------------------------
prepared_df = pd.DataFrame(
    reduced_data,
    columns=["PC1", "PC2"]
)

prepared_df["Cluster"] = labels

prepared_df.to_csv("prepared_dataset.csv", index=False)

print("\nPrepared dataset saved as prepared_dataset.csv")
print("\nTask 14 Completed Successfully!")