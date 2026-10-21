import json
import re
from collections import defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DICTIONARIES_DIR = BASE_DIR / "dictionaries"
CORPUS_PATH = BASE_DIR / "data" / "processed" / "corpus.json"
OUTPUT_PATH = BASE_DIR / "data" / "processed" / "material_vectors.json"


def load_json(path: Path):
  if not path.exists():
    return []
  with path.open("r", encoding="utf-8") as file:
    return json.load(file)


def load_and_group_corpus(corpus_path: Path) -> dict:
  """Carga corpus.json y agrupa t0do el texto perteneciente al mismo paper_id en un solo string."""
  raw_corpus = load_json(corpus_path)
  paper_texts = defaultdict(list)

  for entry in raw_corpus:
    paper_id = entry.get("paper_id")
    text = entry.get("text", "").strip()
    if paper_id and text:
      paper_texts[paper_id].append(text)

  # Unir todos los fragmentos (abstract, results, conclusions, etc.) de cada artículo
  return {
      paper_id: " ".join(fragments)
      for paper_id, fragments in paper_texts.items()
  }


def make_patterns(dictionary: dict) -> dict:
  patterns = {}
  for label, aliases in dictionary.items():
    usable_aliases = {alias for alias in aliases if alias != "Be"}
    alternatives = "|".join(
        re.escape(alias)
        for alias in sorted(usable_aliases, key=len, reverse=True)
    )
    patterns[label] = re.compile(
        rf"(?<!\w)(?:{alternatives})(?!\w)", re.IGNORECASE
    )
  return patterns


def get_frequencies(text: str, patterns: dict) -> dict:
  return {
      label: len(pattern.findall(text)) for label, pattern in patterns.items()
  }


def build_frequency_vectors(
    grouped_papers: dict,
    materials: dict,
    applications: dict,
    properties: dict,
    mode: str = "mentions",
) -> dict:
  if mode not in {"mentions", "documents"}:
    raise ValueError("Selecciona 'mentions' o 'documents' en mode")

  material_patterns = make_patterns(materials)
  app_patterns = make_patterns(applications)
  prop_patterns = make_patterns(properties)

  feature_names = [f"application:{name}" for name in applications] + [
      f"property:{name}" for name in properties
  ]

  vectors = {material: [0] * len(feature_names) for material in materials}
  paper_counts = {material: 0 for material in materials}

  for paper_id, text in grouped_papers.items():
    if not text:
      continue

    material_frequency = get_frequencies(text, material_patterns)
    present_materials = [
        name for name, count in material_frequency.items() if count
    ]
    if not present_materials:
      continue

    app_counts = get_frequencies(text, app_patterns)
    prop_counts = get_frequencies(text, prop_patterns)
    frequency_values = list(app_counts.values()) + list(prop_counts.values())
    if mode == "documents":
      frequency_values = [int(count > 0) for count in frequency_values]

    for material in present_materials:
      paper_counts[material] += 1
      vectors[material] = [
          old + count
          for old, count in zip(vectors[material], frequency_values)
      ]

  return {
      "mode": mode,
      "features": feature_names,
      "paper_counts": paper_counts,
      "vectors": vectors,
  }


def main() -> None:
  materials = load_json(DICTIONARIES_DIR / "materials.json")
  applications = load_json(DICTIONARIES_DIR / "applications.json")
  properties = load_json(DICTIONARIES_DIR / "properties.json")

  # Cargar y agrupar directamente el corpus procesado
  grouped_papers = load_and_group_corpus(CORPUS_PATH)

  results = build_frequency_vectors(
      grouped_papers, materials, applications, properties
  )
  OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
  OUTPUT_PATH.write_text(
      json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
  )

  print(f"Materiales evaluados: {len(materials)}")
  print(f"Características por vector: {len(results['features'])}")
  print(f"Artículos procesados (desde corpus.json): {len(grouped_papers)}")
  print(f"Matriz de vectores guardada en: {OUTPUT_PATH}")


if __name__ == "__main__":
  main()