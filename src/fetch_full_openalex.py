"""
fetch_fulltext.py

Para los papers de data/processed/papers.json:
  1. Consulta a OpenAlex cuáles tienen TEI XML (GROBID) disponible (gratis, es metadata).
  2. Descarga el XML de esos papers (cuesta créditos) y lo guarda en data/raw/fulltext_xml/.
  3. Extrae las secciones Results / Conclusions y guarda data/processed/fulltext.json.

Uso:
    set OPENALEX_API_KEY=tu_clave            (Windows)   /   export OPENALEX_API_KEY=tu_clave
    python fetch_fulltext.py --check         # solo cuenta cuántos tienen XML, no gasta créditos
    python fetch_fulltext.py                 # descarga y extrae
"""
from __future__ import annotations

import argparse
import json
import os
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

API_URL = "https://api.openalex.org/works"
CONTENT_URL = "https://content.openalex.org/works/{work_id}.grobid-xml"

PAPERS_PATH = Path("data/processed/papers.json")
XML_DIR = Path("data/raw/fulltext_xml")
OUTPUT_PATH = Path("data/processed/fulltext.json")

TEI = {"tei": "http://www.tei-c.org/ns/1.0"}

# Palabras que identifican las secciones que te interesan (en minúsculas).
# Ajusta esta lista cuando revises los encabezados reales de tus papers.
SECTION_KEYWORDS = {
    "results": ["result"],
    "conclusions": ["conclusion", "concluding", "summary"],
    # Secciones típicas de artículos tipo Roadmap / revisión
    "roadmap": ["status", "challenge", "advances in science"],
}


OPENALEX_KEY = "ZYHKyEbwwPr2lk4rEH8ioX"

def api_key() -> str:
    key = OPENALEX_KEY or os.environ.get("OPENALEX_KEY", "")
    if not key:
        raise SystemExit("Falta la clave de API para OpenAlex.")
    return key


def short_id(openalex_url: str) -> str:
    """'https://openalex.org/W123' -> 'W123'"""
    return openalex_url.rstrip("/").split("/")[-1]


def check_availability(work_ids: list, key: str) -> dict:
    """Devuelve {work_id: True/False} según has_content.grobid_xml. Es metadata: no cuesta créditos."""
    available = {}
    for i in range(0, len(work_ids), 50):
        batch = work_ids[i:i + 50]
        params = {
            "filter": "openalex:" + "|".join(batch),
            "select": "id,has_content",
            "per_page": 100,
            "api_key": key,
        }
        resp = requests.get(API_URL, params=params, timeout=30)
        resp.raise_for_status()
        for work in resp.json().get("results", []):
            has_content = work.get("has_content") or {}
            available[short_id(work["id"])] = bool(has_content.get("grobid_xml"))
    return available


def download_xml(work_id: str, key: str) -> Path | None:
    """Descarga el XML a disco. Si ya existe, no vuelve a pagar."""
    path = XML_DIR / f"{work_id}.xml"
    if path.exists():
        return path
    resp = requests.get(CONTENT_URL.format(work_id=work_id), params={"api_key": key}, timeout=60)
    if resp.status_code != 200:
        print(f"  {work_id}: HTTP {resp.status_code}, se omite")
        return None
    XML_DIR.mkdir(parents=True, exist_ok=True)
    path.write_bytes(resp.content)
    return path


def paragraph_text(p) -> str:
    """
    Texto de un párrafo TEI. GROBID suele marcar cada oración con <s>; si se unen
    sin separador quedan pegadas ('materials.The'). Aquí se unen con un espacio.
    """
    sentences = p.findall("tei:s", TEI)
    if sentences:
        parts = ["".join(s.itertext()) for s in sentences]
    else:
        parts = ["".join(p.itertext())]
    return " ".join(" ".join(part.split()) for part in parts if part.strip())


def extract_sections(xml_path: Path) -> dict:
    """
    Lee el TEI y devuelve:
      {"results": "texto...", "conclusions": "texto...", "all_headings": [...]}
    all_headings sirve para depurar: te muestra cómo se llaman realmente las secciones.
    """
    root = ET.parse(xml_path).getroot()
    out = {name: "" for name in SECTION_KEYWORDS}
    headings = []

    for div in root.findall(".//tei:text/tei:body/tei:div", TEI):
        head = div.find("tei:head", TEI)
        title = "".join(head.itertext()).strip() if head is not None else ""
        headings.append(title)
        title_low = title.lower()

        paragraphs = [paragraph_text(p) for p in div.findall("tei:p", TEI)]
        text = " ".join(t for t in paragraphs if t)

        for name, keywords in SECTION_KEYWORDS.items():
            if any(k in title_low for k in keywords):
                out[name] = (out[name] + " " + text).strip()

    out["all_headings"] = headings
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="solo contar disponibilidad, sin descargar")
    args = parser.parse_args()

    key = api_key()
    papers = json.loads(PAPERS_PATH.read_text(encoding="utf-8"))
    ids = [short_id(p["id"]) for p in papers]

    availability = check_availability(ids, key)
    con_xml = [i for i in ids if availability.get(i)]
    print(f"Papers en el corpus: {len(ids)}")
    print(f"Con TEI XML disponible: {len(con_xml)}")

    if args.check:
        return

    results = []
    for n, work_id in enumerate(con_xml, 1):
        print(f"[{n}/{len(con_xml)}] {work_id}")
        path = download_xml(work_id, key)
        if path is None:
            continue
        try:
            sections = extract_sections(path)
        except ET.ParseError:
            print(f"  {work_id}: XML inválido, se omite")
            continue
        results.append({"id": work_id, **sections})
        time.sleep(0.2)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Guardado en {OUTPUT_PATH.resolve()}")
    for name in SECTION_KEYWORDS:
        n = sum(1 for r in results if r[name])
        print(f"Con sección {name}: {n}")


if __name__ == "__main__":
    main()