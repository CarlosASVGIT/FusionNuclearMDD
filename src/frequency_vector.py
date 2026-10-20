import json
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DICTIONARIES_DIR = BASE_DIR / "dictionaries"
PAPERS_PATH = BASE_DIR / "src" / "data" / "processed" / "papers.json"
FULLTEXT_PATH = BASE_DIR / "src" / "data" / "processed" / "fulltext.json"  # <-- Ruta a tu JSON de texto completo
OUTPUT_PATH = BASE_DIR / "src" / "data" / "processed" / "material_vectors.json"


def load_json(path: Path):
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def merge_paper_sources(papers_list: list, fulltext_list: list) -> list:
    """Combina metadata (papers.json) con secciones de texto (fulltext.json) usando el ID."""
    papers_map = {p["id"]: dict(p) for p in papers_list if "id" in p}
    
    # Integrar secciones completas de texto
    for ft in fulltext_list:
        paper_id = ft.get("id")
        if not paper_id:
            continue
        if paper_id not in papers_map:
            papers_map[paper_id] = ft
        else:
            # Añadir o sobrescribir campos de texto
            for field in ["results", "conclusions", "roadmap"]:
                if ft.get(field):
                    papers_map[paper_id][field] = ft[field]

    return list(papers_map.values())


def make_patterns(dictionary: dict) -> dict:
    patterns = {}
    for label, aliases in dictionary.items():
        usable_aliases = {alias for alias in aliases if alias != "Be"}
        alternatives = "|".join(
            re.escape(alias) for alias in sorted(usable_aliases, key=len, reverse=True)
        )
        patterns[label] = re.compile(
            rf"(?<!\w)(?:{alternatives})(?!\w)", re.IGNORECASE
        )
    return patterns


def get_frequencies(text: str, patterns: dict) -> dict:
    return {label: len(pattern.findall(text)) for label, pattern in patterns.items()}


def build_frequency_vectors(
    papers: list,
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

    feature_names = [
        f"application:{name}" for name in applications
    ] + [
        f"property:{name}" for name in properties
    ]

    vectors = {material: [0] * len(feature_names) for material in materials}
    paper_counts = {material: 0 for material in materials}

    for paper in papers:
        # CONCATENAMOS TODAS LAS SECCIONES DISPONIBLES DE CADA PAPER
        text_sections = [
            paper.get("title"),
            paper.get("abstract"),
            paper.get("results"),
            paper.get("conclusions"),
            paper.get("roadmap"),
        ]
        text = " ".join(
            part for part in text_sections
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
    
    # Cargar ambas fuentes de datos
    papers_raw = load_json(PAPERS_PATH)
    fulltext_raw = load_json(FULLTEXT_PATH)
    
    # Unificar metadata con secciones completas
    merged_papers = merge_paper_sources(papers_raw, fulltext_raw)

    results = build_frequency_vectors(merged_papers, materials, applications, properties)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"Materiales evaluados: {len(materials)}")
    print(f"Características por vector: {len(results['features'])}")
    print(f"Artículos procesados (unificados): {len(merged_papers)}")
    print(f"Matriz de vectores guardada en: {OUTPUT_PATH}")

if __name__ == "__main__":
    main()