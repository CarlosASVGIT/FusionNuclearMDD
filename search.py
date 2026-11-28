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

  # Material Find & Search
  def _find_material(self, query: str):
    """Identifica si la consulta corresponde a un material."""

    query_lower = query.strip().casefold()

    for material in self.materials:
      if material.casefold() == query_lower:
        return material

    return None

  def search_material(self, query: str, top_k: int = 5):
    """Devuelve las propiedades y aplicaciones más relevantes
    de un material."""

    material = self._find_material(query)

    if material is None:
      print(f"No se encontró el material: '{query}'")
      return pd.DataFrame(), pd.DataFrame()

    # Obtener la fila correspondiente al material
    material_index = self.materials.index(material)
    scores = self.matrix[material_index, :]

    properties = []
    applications = []

    # Recorrer las características del material
    for i, feature in enumerate(self.features):

      if scores[i] <= 0:
        continue

      category, _, name = feature.partition(":")

      result = {
          "Caracteristica": name,
          "Relevance_Score": scores[i]
      }

      if category == "property":
        properties.append(result)

      elif category == "application":
        applications.append(result)

    # Crear DataFrames
    df_properties = pd.DataFrame(properties)
    df_applications = pd.DataFrame(applications)

    # Ordenar propiedades por relevancia
    if not df_properties.empty:
      df_properties = df_properties.sort_values(
          by="Relevance_Score",
          ascending=False
      ).head(top_k).reset_index(drop=True)

    # Ordenar aplicaciones por relevancia
    if not df_applications.empty:
      df_applications = df_applications.sort_values(
          by="Relevance_Score",
          ascending=False
      ).head(top_k).reset_index(drop=True)

    return df_properties, df_applications

def main():
  engine = MaterialSearchEngine(
      VECTORS_PATH,
      DICTIONARIES_DIR
  )

  print("=" * 65)
  print(" SYSTEM: BÚSQUEDA Y RANKING DE MATERIALES PARA FUSIÓN NUCLEAR")
  print("=" * 65)

  while True:
    query = input(
        '\nIngrese material, aplicación o propiedad '
        '(o "exit" para salir): '
    ).strip()

    if query.lower() in {"exit", "salir"}:
      break

    if not query:
      continue

    material = engine._find_material(query)

    # Búsqueda de material -> propiedades y aplicaciones
    if material is not None:

      properties, applications = engine.search_material(
          material,
          top_k=5
      )

      print(f"\nMATERIAL: {material}")
      print(
          f"Total de artículos: "
          f"{engine.paper_counts.get(material, 0)}"
      )

      print("\nTOP 5 PROPIEDADES MÁS RELEVANTES\n")

      if not properties.empty:
        print(properties.to_string(index=False))
      else:
        print("No se encontraron propiedades registradas.")

      print("\nTOP 5 APLICACIONES MÁS RELEVANTES\n")

      if not applications.empty:
        print(applications.to_string(index=False))
      else:
        print("No se encontraron aplicaciones registradas.")

    # Búsqueda de propiedades y aplicaciones -> materiales
    else:

      results = engine.search(query, top_k=5)

      if not results.empty:
        print(f"\nTOP 5 MATERIALES PARA: '{query}'\n")
        print(results.to_string(index=False))


if __name__ == "__main__":
  main()
