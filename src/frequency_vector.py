"""Vectores de frecuencia de aplicaciones y propiedades por material.

Ejecutar desde cualquier directorio:
    python src/frequency_vector.py

Lee los diccionarios en dictionaries/ y los artículos en
src/data/processed/papers.json. Genera src/data/processed/material_vectors.json.
"""

import json
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DICTIONARIES_DIR = BASE_DIR / "dictionaries"
PAPERS_PATH = BASE_DIR / "src" / "data" / "processed" / "papers.json"
OUTPUT_PATH = BASE_DIR / "src" / "data" / "processed" / "material_vectors.json"


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def make_patterns(dictionary: dict) -> dict:
    """Identificar un mismo concepto que aparece escrito de diferentes maneras."""
    patterns = {}
    for label, aliases in dictionary.items():
        # Excluimos el termino 'Be' (beryllium), donde puede confundirse por la palabra 'be'
        usable_aliases = {alias for alias in aliases if alias != "Be"}
        alternatives = "|".join(
            re.escape(alias) for alias in sorted(usable_aliases, key=len, reverse=True)
        )
        patterns[label] = re.compile(
            rf"(?<!\w)(?:{alternatives})(?!\w)", re.IGNORECASE
        )
    return patterns


def get_frequencies(text: str, patterns: dict) -> dict:
    """Cuenta la cantidad de veces que se menciona cada concepto, incluidos sus sinónimos."""
    return {label: len(pattern.findall(text)) for label, pattern in patterns.items()}


def build_frequency_vectors(
    papers: list,
    materials: dict,
    applications: dict,
    properties: dict,
    mode: str = "mentions",
) -> dict:
    """Devuelve el vector de cada material.

    mode='mentions': suma apariciones de aplicaciones y propiedades por paper.
    mode='documents': suma 1 por característica presente en cada paper.

    Una característica se asigna a los materiales mencionados en el mismo
    artículo; esto indica coocurrencia, no necesariamente una relación causal.
    """
    if mode not in {"mentions", "documents"}:
        raise ValueError("Selecciona 'mentions' o 'documents' en mode")

    material_patterns = make_patterns(materials)
    app_patterns = make_patterns(applications)
    prop_patterns = make_patterns(properties)

    feature_names = [
        f"application:{name}" for name in applications
    ] + [
        f"property:{name}" for name in properties
    ]

    vectors = {material: [0] * len(feature_names) for material in materials}
    paper_counts = {material: 0 for material in materials}

    for paper in papers:
        text = " ".join(
            part for part in [paper.get("title"), paper.get("abstract")]
            if isinstance(part, str) and part.strip()
        )
        if not text:
            continue

        material_frequency = get_frequencies(text, material_patterns)
        present_materials = [name for name, count in material_frequency.items() if count]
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
    papers = load_json(PAPERS_PATH)

    results = build_frequency_vectors(papers, materials, applications, properties)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"Materiales: {len(materials)}")
    print(f"Características por vector: {len(results['features'])}")
    print(f"Artículos procesados: {len(papers)}")
    print(f"Archivo guardado en: {OUTPUT_PATH}")
    for material, vector in results["vectors"].items():
        print(f"{material}: {vector}  (papers: {results['paper_counts'][material]})")

main()
