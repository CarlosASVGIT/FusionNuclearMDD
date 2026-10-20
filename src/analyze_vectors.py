import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA

# Configuración de rutas
BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_PATH = BASE_DIR / "src" / "data" / "processed" / "material_vectors.json"


def load_vectors(path: Path) -> dict:
  with open(path, "r", encoding="utf-8") as f:
    return json.load(f)


def apply_chi2_weighting(raw_matrix: np.ndarray) -> np.ndarray:
  """Aplica la ponderación de residuos Chi-cuadrada para eliminar sesgos de frecuencia."""
  # Añadir constante pequeña para evitar divisiones por cero en matrices dispersas
  obs = raw_matrix + 1e-5
  _, _, _, expected = chi2_contingency(obs)

  # Residuos ajustados
  weighted_matrix = (obs - expected) / np.sqrt(expected)
  return weighted_matrix


def main() -> None:
  data = load_vectors(INPUT_PATH)
  materials = list(data["vectors"].keys())
  features = data["features"]

  # Convertir a matriz NumPy (filas: materiales, columnas: propiedades/aplicaciones)
  raw_matrix = np.array([data["vectors"][m] for m in materials], dtype=float)

  # Filtrar materiales que no registraron coocurrencias
  valid_mask = raw_matrix.sum(axis=1) > 0
  materials = [m for m, valid in zip(materials, valid_mask) if valid]
  raw_matrix = raw_matrix[valid_mask]

  print(
      f"Procesando {len(materials)} materiales válidos con {len(features)}"
      " características..."
  )

  # --- Paso 1: Ponderación Chi-cuadrada ---
  weighted_matrix = apply_chi2_weighting(raw_matrix)

  # --- Paso 2: Reducción de Dimensionalidad (PCA 3D) ---
  pca = PCA(n_components=3)
  coords_3d = pca.fit_transform(weighted_matrix)
  variance = np.sum(pca.explained_variance_ratio_) * 100
  print(f"Varianza explicada acumulada (PCA 3D): {variance:.2f}%")

  # --- Paso 3: Agrupamiento (Clustering) ---
  # K-Means
  n_clusters = min(3, len(materials))
  kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
  kmeans_labels = kmeans.fit_predict(weighted_matrix)

  # DBSCAN
  dbscan = DBSCAN(eps=1.2, min_samples=2)
  dbscan_labels = dbscan.fit_predict(weighted_matrix)

  # Estructurar resultados
  df_results = pd.DataFrame({
      "Material": materials,
      "PCA_1": coords_3d[:, 0],
      "PCA_2": coords_3d[:, 1],
      "PCA_3": coords_3d[:, 2],
      "Cluster_KMeans": kmeans_labels,
      "Cluster_DBSCAN": dbscan_labels,
  })

  print("\n--- Resultados de Clustering ---")
  print(df_results[["Material", "Cluster_KMeans", "Cluster_DBSCAN"]])

  # --- Paso 4: Visualización 3D ---
  fig = plt.figure(figsize=(10, 8))
  ax = fig.add_subplot(111, projection="3d")

  scatter = ax.scatter(
      df_results["PCA_1"],
      df_results["PCA_2"],
      df_results["PCA_3"],
      c=df_results["Cluster_KMeans"],
      cmap="viridis",
      s=120,
      edgecolors="k",
  )

  for i, name in enumerate(materials):
    ax.text(
        df_results["PCA_1"][i],
        df_results["PCA_2"][i],
        df_results["PCA_3"][i],
        f"  {name}",
        size=9,
    )

  ax.set_title("Clusters de Materiales (PCA 3D + K-Means)")
  ax.set_xlabel("Componente Principal 1")
  ax.set_ylabel("Componente Principal 2")
  ax.set_zlabel("Componente Principal 3")
  plt.colorbar(scatter, label="ID de Cluster (K-Means)")

  plt.tight_layout()
  plt.show()


if __name__ == "__main__":
  main()