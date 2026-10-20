import json
import re
from pathlib import Path
import numpy as np
import pandas as pd

# Rutas
BASE_DIR = Path(__file__).resolve().parent
DICTIONARIES_DIR = BASE_DIR / "dictionaries"
VECTORS_PATH = BASE_DIR / "src" / "data" / "processed" / "material_vectors.json"


class MaterialSearchEngine:

  def __init__(self, vectors_path: Path, dicts_dir: Path):
    # Cargar vectores y características guardadas
    with open(vectors_path, "r", encoding="utf-8") as f:
      self.data = json.load(f)

    self.features = self.data["features"]
    self.materials = list(self.data["vectors"].keys())
    self.paper_counts = self.data["paper_counts"]

    # Matriz NumPy de materiales (Filas: Materiales, Columnas: Features)
    self.matrix = np.array(
        [self.data["vectors"][m] for m in self.materials], dtype=float
    )

    # Cargar diccionarios para hacer coincidencia de alias en la consulta
    self.app_dict = self._load_json(dicts_dir / "applications.json")
    self.prop_dict = self._load_json(dicts_dir / "properties.json")

  def _load_json(self, path: Path) -> dict:
    if path.exists():
      with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
    return {}

  def _parse_query_to_features(self, query: str) -> list:
    """Identifica qué columnas/features de la matriz corresponden a los términos de la consulta."""
    matched_indices = []
    matched_names = []

    query_lower = query.lower()

    # 1. Buscar coincidencias en Aplicaciones
    for app_label, aliases in self.app_dict.items():
      feature_name = f"application:{app_label}"
      if feature_name in self.features:
        for alias in aliases:
          if re.search(rf"\b{re.escape(alias)}\b", query_lower, re.IGNORECASE):
            idx = self.features.index(feature_name)
            if idx not in matched_indices:
              matched_indices.append(idx)
              matched_names.append(feature_name)
            break

    # 2. Buscar coincidencias en Propiedades
    for prop_label, aliases in self.prop_dict.items():
      feature_name = f"property:{prop_label}"
      if feature_name in self.features:
        for alias in aliases:
          if re.search(rf"\b{re.escape(alias)}\b", query_lower, re.IGNORECASE):
            idx = self.features.index(feature_name)
            if idx not in matched_indices:
              matched_indices.append(idx)
              matched_names.append(feature_name)
            break

    return matched_indices, matched_names

  def search(self, query: str, top_k: int = 5) -> pd.DataFrame:
    """Procesa la consulta y devuelve los mejores top_k materiales."""
    indices, feature_names = self._parse_query_to_features(query)

    if not indices:
      print(
          f"⚠️ No se identificaron características registradas para la consulta:"
          f" '{query}'"
      )
      return pd.DataFrame()

    print(
        f"🔎 Características identificadas en la consulta: {', '.join(feature_names)}"
    )

    # Calcular la puntuación acumulada para cada material en los índices detectados
    scores = self.matrix[:, indices].sum(axis=1)

    # Crear dataframe con los resultados
    results = []
    for i, material in enumerate(self.materials):
      if scores[i] > 0:  # Filtrar solo materiales con coocurrencia registrada
        results.append({
            "Material": material,
            "Relevance_Score": int(scores[i]),
            "Total_Papers_Mencionados": self.paper_counts[material],
        })

    df = pd.DataFrame(results)
    if df.empty:
      print("❌ Ningún material registró menciones para estas características.")
      return pd.DataFrame()

    # Ordenar por mayor puntuación
    df = df.sort_values(by="Relevance_Score", ascending=False).reset_index(
        drop=True
    )
    return df.head(top_k)


def main():
  engine = MaterialSearchEngine(VECTORS_PATH, DICTIONARIES_DIR)

  print("=" * 65)
  print(" SYSTEM: BÚSQUEDA Y RANKING DE MATERIALES PARA FUSIÓN NUCLEAR")
  print("=" * 65)

  while True:
    query = input(
        '\nIngrese requerimiento/aplicación/propiedad (o "exit" para salir): '
    )
    if query.lower() in {"exit", "salir"}:
      break

    results = engine.search(query, top_k=5)

    if not results.empty:
      print(f"\n🏆 TOP 5 MATERIALES PARA: '{query}'\n")
      print(results.to_string(index=False))


if __name__ == "__main__":
  main()