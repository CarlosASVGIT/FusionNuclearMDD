import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, spearmanr
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from plot_pca_biplot import plot_pca_biplot

# Configuración de rutas
BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_PATH = BASE_DIR / "src" / "data" / "processed" / "material_vectors.json"
EVAL_CSV_PATH = BASE_DIR / "src" / "data" / "processed" / "chi2_bias_evaluation.csv"

# Ground truth esperado según la literatura de fusión (ajustar según Tabla X del reporte)
EXPECTED_MATERIALS = {
    "application:divertor": {"tungsten", "CuCrZr", "beryllium", "molybdenum alloy", "SiC/SiC"},
    "application:first wall": {"tungsten", "beryllium", "EUROFER97", "F82H", "liquid lithium"},
    "application:breeding blanket": {"EUROFER97", "Pb-Li eutectic", "flibe", "Li4SiO4", "Li2TiO3", "beryllium"},
    "application:vacuum vessel": {"austenitic stainless steel", "EUROFER97", "nickel superalloy"},
    "application:magnet system": {"niobium alloy", "austenitic stainless steel", "CuCrZr"},
    "application:shielding": {"tungsten", "austenitic stainless steel", "EUROFER97", "Pb-Li eutectic"},
    "application:coolant system": {"flibe", "Pb-Li eutectic", "liquid lithium", "EUROFER97", "CuCrZr"},
    "property:thermal conductivity": {"tungsten", "CuCrZr", "beryllium", "SiC/SiC", "molybdenum alloy"},
    "property:tritium breeding performance": {"Pb-Li eutectic", "flibe", "Li4SiO4", "Li2TiO3", "beryllium"},
    "property:activation": {"EUROFER97", "F82H", "SiC/SiC", "vanadium alloy", "ODS steel"},
}


def load_vectors(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def apply_chi2_weighting(raw_matrix: np.ndarray) -> np.ndarray:
    """Aplica la ponderación de residuos Chi-cuadrada para eliminar sesgos de frecuencia."""
    obs = raw_matrix + 1e-5
    _, _, _, expected = chi2_contingency(obs)
    weighted_matrix = (obs - expected) / np.sqrt(expected)
    return weighted_matrix


def get_rank_position(vector: np.ndarray, target_idx: int) -> int:
    """Devuelve la posición 1-indexada (1 = primero) de un material en el ranking descendente."""
    if target_idx is None:
        return -1
    order = np.argsort(-vector)
    return int(np.where(order == target_idx)[0][0]) + 1


def evaluate_chi2_bias_reduction(
    raw_matrix: np.ndarray,
    weighted_matrix: np.ndarray,
    materials: list[str],
    features: list[str],
    global_freq: np.ndarray,
    expected_dict: dict[str, set[str]],
    out_csv: Path,
) -> pd.DataFrame:
    """
    Ejecuta la evaluación experimental de reducción de sesgo por frecuencia:
    - Correlación de Spearman con frecuencia global (crudo vs chi2)
    - Correlación de Spearman entre rankings
    - Solapamiento Top-5, posición del tungsteno y Precisión@5
    """
    tungsten_idx = materials.index("tungsten") if "tungsten" in materials else None
    records = []

    for j, feat in enumerate(features):
        col_raw = raw_matrix[:, j]
        col_chi2 = weighted_matrix[:, j]

        # Filtrar características con al menos 3 materiales con conteo no nulo
        non_zero_count = int(np.sum(col_raw > 0))
        if non_zero_count < 3:
            continue

        # 3. Correlaciones de Spearman (scipy.stats.spearmanr usa rangos promedio para empates por defecto)
        rho_raw_f, _ = spearmanr(col_raw, global_freq)
        rho_chi2_f, _ = spearmanr(col_chi2, global_freq)
        rho_raw_chi2, _ = spearmanr(col_raw, col_chi2)

        # 4. Top-5 rankings e intersección de conjuntos
        top5_raw_idx = np.argsort(-col_raw)[:5]
        top5_chi2_idx = np.argsort(-col_chi2)[:5]

        top5_raw_set = {materials[i] for i in top5_raw_idx}
        top5_chi2_set = {materials[i] for i in top5_chi2_idx}
        overlap_top5 = len(top5_raw_set.intersection(top5_chi2_set))

        # Posición del Tungsteno (1 = cima del ranking)
        w_pos_raw = get_rank_position(col_raw, tungsten_idx)
        w_pos_chi2 = get_rank_position(col_chi2, tungsten_idx)

        # Precisión@5 frente a materiales esperados en la literatura (si la característica está mapeada)
        expected_set = expected_dict.get(feat)
        if expected_set:
            p_at_5_raw = len(top5_raw_set.intersection(expected_set)) / 5.0
            p_at_5_chi2 = len(top5_chi2_set.intersection(expected_set)) / 5.0
        else:
            p_at_5_raw = np.nan
            p_at_5_chi2 = np.nan

        records.append({
            "Caracteristica": feat,
            "Mat_No_Nulos": non_zero_count,
            "rho_crudo_f": rho_raw_f,
            "rho_chi2_f": rho_chi2_f,
            "Reduccion_Sesgo": rho_raw_f - rho_chi2_f,
            "rho_crudo_chi2": rho_raw_chi2,
            "Solapamiento_Top5": overlap_top5,
            "Pos_W_Crudo": w_pos_raw,
            "Pos_W_Chi2": w_pos_chi2,
            "Precision@5_Crudo": p_at_5_raw,
            "Precision@5_Chi2": p_at_5_chi2,
            "Top5_Chi2": ", ".join(materials[i] for i in top5_chi2_idx),
        })

    # 5. Guardar tabla por característica y resumir con medias
    df_eval = pd.DataFrame(records)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_eval.to_csv(out_csv, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 75)
    print("📊 EVALUACIÓN EXPERIMENTAL DE REDUCCIÓN DE SESGO (CONTEO CRUDO vs. CHI-2)")
    print("=" * 75)
    print(f"Características evaluadas (>= 3 materiales no nulos): {len(df_eval)} de {len(features)}")
    print(f"• Media rho(crudo, freq_global):  {df_eval['rho_crudo_f'].mean():.4f}")
    print(f"• Media rho(chi2, freq_global):   {df_eval['rho_chi2_f'].mean():.4f}")
    print(f"• Reducción promedio de sesgo:    {df_eval['Reduccion_Sesgo'].mean():+.4f}")
    print(f"• Media rho(crudo, chi2):         {df_eval['rho_crudo_chi2'].mean():.4f}")
    print(f"• Solapamiento promedio Top-5:    {df_eval['Solapamiento_Top5'].mean():.2f} / 5 materiales")
    if tungsten_idx is not None:
        print(f"• Posición media Tungsteno:       {df_eval['Pos_W_Crudo'].mean():.2f} (Crudo) -> {df_eval['Pos_W_Chi2'].mean():.2f} (Chi2)")
    if df_eval["Precision@5_Chi2"].notna().any():
        print(f"• Media Precisión@5 (Crudo):      {df_eval['Precision@5_Crudo'].mean():.4f}")
        print(f"• Media Precisión@5 (Chi2):       {df_eval['Precision@5_Chi2'].mean():.4f}")
    print(f"\nTabla detallada exportada a: {out_csv}\n")

    return df_eval


def main() -> None:
    data = load_vectors(INPUT_PATH)
    materials = list(data["vectors"].keys())
    features = data["features"]

    # 1. Cargar matriz O y frecuencias globales f por material
    raw_matrix = np.array([data["vectors"][m] for m in materials], dtype=float)
    paper_counts_dict = data.get("paper_counts", {})

    # Filtrar materiales que no registraron coocurrencias
    valid_mask = raw_matrix.sum(axis=1) > 0
    materials = [m for m, valid in zip(materials, valid_mask) if valid]
    raw_matrix = raw_matrix[valid_mask]

    # 2. Calcular frecuencia global f por material (usa paper_counts si existe, si no suma marginal de fila)
    if paper_counts_dict:
        global_freq = np.array([paper_counts_dict.get(m, 0) for m in materials], dtype=float)
    else:
        global_freq = raw_matrix.sum(axis=1)

    print(
        f"Procesando {len(materials)} materiales válidos con {len(features)}"
        " características..."
    )

    # --- Paso 1: Ponderación Chi-cuadrada (Matriz R) ---
    weighted_matrix = apply_chi2_weighting(raw_matrix)

    # --- Paso 1.5: Evaluación experimental de sesgo y rankings ---
    evaluate_chi2_bias_reduction(
        raw_matrix=raw_matrix,
        weighted_matrix=weighted_matrix,
        materials=materials,
        features=features,
        global_freq=global_freq,
        expected_dict=EXPECTED_MATERIALS,
        out_csv=EVAL_CSV_PATH,
    )

    # --- Paso 2: Reducción de Dimensionalidad (PCA 2D) ---
    pca = PCA(n_components=2)
    coords_2d = pca.fit_transform(weighted_matrix)
    variance = np.sum(pca.explained_variance_ratio_) * 100
    print(f"Varianza explicada acumulada (PCA 2D): {variance:.2f}%")

    # --- Paso 3: Agrupamiento (Clustering) ---
    n_clusters = min(4, len(materials))
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    kmeans_labels = kmeans.fit_predict(weighted_matrix)

    dbscan = DBSCAN(eps=8, min_samples=2)
    dbscan_labels = dbscan.fit_predict(weighted_matrix)

    df_results = pd.DataFrame({
        "Material": materials,
        "PCA_1": coords_2d[:, 0],
        "PCA_2": coords_2d[:, 1],
        "Cluster_KMeans": kmeans_labels,
        "Cluster_DBSCAN": dbscan_labels,
    })

    print("\n--- Resultados de Clustering ---")
    print(df_results[["Material", "Cluster_KMeans", "Cluster_DBSCAN"]])

    # --- Paso 4: Visualización 2D (biplot) ---
    plot_pca_biplot(
        coords_2d, pca.components_, pca.explained_variance_,
        pca.explained_variance_ratio_, materials, features,
        top_k=10, out_path=BASE_DIR / "pca_biplot_kmeans.png",
        cluster_labels=kmeans_labels, cluster_name="K-Means",
        title="Materiales en PCA 2D + K-Means", show=True,
    )
    plot_pca_biplot(
        coords_2d, pca.components_, pca.explained_variance_,
        pca.explained_variance_ratio_, materials, features,
        top_k=10, out_path=BASE_DIR / "pca_biplot_dbscan.png",
        cluster_labels=dbscan_labels, cluster_name="DBSCAN",
        title="Materiales en PCA 2D + DBSCAN", show=True,
    )


if __name__ == "__main__":
    main()