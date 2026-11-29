import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_PATH = BASE_DIR / "src" / "data" / "processed" / "material_vectors.json"


def get_weighted_matrix(path: Path) -> np.ndarray:
  with open(path, "r", encoding="utf-8") as f:
    data = json.load(f)

  raw = np.array(list(data["vectors"].values()), dtype=float)
  raw = raw[raw.sum(axis=1) > 0]  # Filtrar materiales sin coocurrencias

  obs = raw + 1e-5
  _, _, _, expected = chi2_contingency(obs)
  return (obs - expected) / np.sqrt(expected)


def main() -> None:
  matrix = get_weighted_matrix(INPUT_PATH)

  # 1. Evaluación K-Means (k = 2 a 6)
  kmeans_rows = []
  for k in range(2, 7):
    labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(
        matrix
    )
    kmeans_rows.append(
        {"k": k, "Silhouette": round(silhouette_score(matrix, labels), 4)}
    )

  print("--- K-MEANS (Silueta) ---")
  print(pd.DataFrame(kmeans_rows).to_string(index=False))

  # 2. Sensibilidad DBSCAN (eps = 4 a 14)
  dbscan_rows = []
  for eps in [4, 6, 8, 10, 12, 14]:
    labels = DBSCAN(eps=eps, min_samples=2).fit_predict(matrix)
    n_clusters = len(set(labels) - {-1})
    n_noise = int(np.sum(labels == -1))

    valid = labels != -1
    sil = (
        round(silhouette_score(matrix[valid], labels[valid]), 4)
        if n_clusters >= 2 and np.sum(valid) > n_clusters
        else np.nan
    )

    dbscan_rows.append({
        "eps": eps,
        "Clusters": n_clusters,
        "Ruido": n_noise,
        "Silhouette": sil,
    })

  print("\n--- DBSCAN (Sensibilidad de eps) ---")
  print(pd.DataFrame(dbscan_rows).to_string(index=False))


if __name__ == "__main__":
  main()