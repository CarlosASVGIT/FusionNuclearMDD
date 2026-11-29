"""
plot_pca_biplot.py

Dibuja un biplot de PCA en 2D:
  - ejes: PC1 y PC2, cada uno con el % de varianza que explica
  - puntos: los materiales proyectados sobre esos dos componentes
  - flechas: los ejes de las dimensiones originales (propiedades y aplicaciones),
    para ver hacia dónde "jala" cada una a los materiales

Este módulo NO calcula el PCA: recibe los resultados que tú obtengas (la parte del
curso la haces tú). Solo dibuja.

Entradas (todas salen de tu propio PCA; con scikit-learn serían estas):
    scores                     -> pca.transform(X)              (n_materiales x n_componentes)
    components                 -> pca.components_               (n_componentes x n_features)
    explained_variance         -> pca.explained_variance_       (n_componentes,)
    explained_variance_ratio   -> pca.explained_variance_ratio_ (n_componentes,)
    material_names             -> lista de n_materiales nombres
    feature_names              -> lista de n_features nombres; los que empiezan con
                                  "property:" o "application:" se colorean distinto

Ejemplo de uso:
    from plot_pca_biplot import plot_pca_biplot
    plot_pca_biplot(scores, pca.components_, pca.explained_variance_,
                    pca.explained_variance_ratio_, material_names, feature_names,
                    top_k=10, out_path="pca_biplot.png")
"""

import textwrap

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D

# --- Paleta (azul y naranja: pasan la validación de separación para daltonismo) ---
COLOR_PROPERTY = "#257de0"      # propiedades
COLOR_APPLICATION = "#f47230"   # aplicaciones
INK = "#191919"                 # texto principal y puntos de materiales
INK_SECONDARY = "#666666"       # texto secundario, ticks
GRID = "#e7e7e7"
BASELINE = "#c2c2c2"
SURFACE = "#ffffff"
FONT = ["Helvetica", "Arial", "DejaVu Sans"]
# Halo del color de fondo: mantiene legibles las etiquetas cuando una flecha las cruza
HALO = [pe.withStroke(linewidth=3, foreground=SURFACE)]


def _kind_and_label(feature_name: str):
    """'property:swelling' -> ('property', 'swelling')."""
    if ":" in feature_name:
        kind, label = feature_name.split(":", 1)
        return kind.strip(), label.strip()
    return "other", feature_name


def _declutter(fig, ax, texts, iterations=120, pad=2.0):
    """
    Separa etiquetas que se encimen. Mueve cada par solapado en la dirección donde
    se solapan menos, en píxeles, hasta que ya no haya cruces (o se agoten las vueltas).
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = ax.transData.inverted()

    for _ in range(iterations):
        boxes = [t.get_window_extent(renderer) for t in texts]
        shifts = [np.zeros(2) for _ in texts]
        moved = False

        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                a, b = boxes[i], boxes[j]
                ox = min(a.x1, b.x1) - max(a.x0, b.x0)
                oy = min(a.y1, b.y1) - max(a.y0, b.y0)
                if ox <= 0 or oy <= 0:
                    continue
                moved = True
                if oy <= ox:  # separar en vertical
                    d = oy / 2 + pad
                    sign = 1 if (a.y0 + a.y1) >= (b.y0 + b.y1) else -1
                    shifts[i][1] += sign * d
                    shifts[j][1] -= sign * d
                else:         # separar en horizontal
                    d = ox / 2 + pad
                    sign = 1 if (a.x0 + a.x1) >= (b.x0 + b.x1) else -1
                    shifts[i][0] += sign * d
                    shifts[j][0] -= sign * d

        if not moved:
            break
        for t, s in zip(texts, shifts):
            if s.any():
                disp = ax.transData.transform(t.get_position()) + s
                t.set_position(inv.transform(disp))


def plot_pca_biplot(
    scores,
    components,
    explained_variance,
    explained_variance_ratio,
    material_names,
    feature_names,
    top_k=10,
    out_path="pca_biplot.png",
    title="PCA de materiales según sus propiedades y aplicaciones",
    cluster_labels=None,
    cluster_name="Cluster",
    show=False,
):
    """
    Dibuja el biplot y devuelve un dict con las cargas (loadings) de cada feature
    sobre PC1 y PC2, útil como tabla de apoyo en el reporte.

    top_k: cuántas flechas mostrar. Se muestran las features más largas en el plano
           PC1-PC2, que son las mejor representadas por esos dos componentes.
           Si hay demasiadas flechas, las etiquetas se amontonan: baja top_k.
    cluster_labels: opcional, una etiqueta por material (p. ej. kmeans.labels_ o las de
           DBSCAN). Cada cluster se distingue por la FORMA del marcador; el -1 de DBSCAN
           (ruido) se dibuja como una X.
    cluster_name: texto de la leyenda, p. ej. "K-Means" -> "K-Means 0", "K-Means 1"...
    show: si es True, además de guardar el archivo abre la ventana (plt.show()).
    """
    scores = np.asarray(scores, dtype=float)[:, :2]
    components = np.asarray(components, dtype=float)[:2]
    explained_variance = np.asarray(explained_variance, dtype=float)[:2]
    ratio = np.asarray(explained_variance_ratio, dtype=float)[:2]

    if scores.shape[1] < 2 or components.shape[0] < 2:
        raise ValueError("Se necesitan al menos 2 componentes principales.")

    # Cargas: cada feature como un vector en el plano PC1-PC2.
    # components.T da la dirección de la feature en cada PC; multiplicar por la
    # desviación estándar del componente (sqrt de su varianza) hace que la longitud
    # de la flecha refleje cuánta varianza de esa feature explican estos dos PC.
    loadings = components.T * np.sqrt(explained_variance)          # (n_features, 2)
    lengths = np.linalg.norm(loadings, axis=1)

    # Escala SOLO visual: las flechas y los puntos viven en escalas distintas, así
    # que se estiran las flechas para que ocupen el mismo rango que los puntos.
    max_score = np.abs(scores).max() or 1.0
    max_load = np.abs(loadings).max() or 1.0
    arrow_scale = 0.9 * max_score / max_load
    tips = loadings * arrow_scale

    shown = [i for i in np.argsort(-lengths)[:top_k] if lengths[i] > 0]

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = FONT
    fig, ax = plt.subplots(figsize=(9.5, 7), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    fig.subplots_adjust(left=0.10, right=0.96, top=0.86, bottom=0.17)

    # Límites que incluyen puntos Y puntas de flecha (las flechas no ajustan solas
    # el rango del eje) más un margen para las etiquetas.
    xs = np.concatenate([scores[:, 0], tips[shown, 0], [0]])
    ys = np.concatenate([scores[:, 1], tips[shown, 1], [0]])
    pad_x = 0.28 * (xs.max() - xs.min() or 1.0)
    pad_y = 0.20 * (ys.max() - ys.min() or 1.0)
    ax.set_xlim(xs.min() - pad_x, xs.max() + pad_x)
    ax.set_ylim(ys.min() - pad_y, ys.max() + pad_y)

    # Líneas de referencia en el origen (hairline)
    ax.axhline(0, color=GRID, linewidth=1, zorder=0)
    ax.axvline(0, color=GRID, linewidth=1, zorder=0)

    # Flechas de las dimensiones originales
    for i in shown:
        kind, _ = _kind_and_label(feature_names[i])
        color = COLOR_APPLICATION if kind == "application" else COLOR_PROPERTY
        x, y = tips[i]
        ax.annotate(
            "", xy=(x, y), xytext=(0, 0),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5,
                            shrinkA=0, shrinkB=0, mutation_scale=10),
            zorder=2,
        )

    # Puntos de materiales. Si hay clusters se distinguen por la FORMA del marcador
    # (no por color): así no se confunden con el azul/naranja de las flechas y se
    # leen igual con daltonismo o en blanco y negro.
    cluster_handles = []
    if cluster_labels is None:
        ax.scatter(scores[:, 0], scores[:, 1], s=55, color=INK,
                   edgecolor=SURFACE, linewidth=1.5, zorder=3)
    else:
        labels_arr = np.asarray(cluster_labels)
        markers = ["o", "s", "^", "D", "P", "v"]
        for lab in sorted(set(labels_arr.tolist())):
            mask = labels_arr == lab
            if lab == -1:  # ruido de DBSCAN
                ax.scatter(scores[mask, 0], scores[mask, 1], s=60, color=INK,
                           marker="x", linewidth=2, zorder=3)
                cluster_handles.append(Line2D([0], [0], marker="x", linestyle="",
                                              color=INK, markersize=7, label="Ruido"))
            else:
                marker = markers[int(lab) % len(markers)]
                ax.scatter(scores[mask, 0], scores[mask, 1], s=70, color=INK,
                           marker=marker, edgecolor=SURFACE, linewidth=1.5, zorder=3)
                cluster_handles.append(Line2D([0], [0], marker=marker, linestyle="",
                                              color=INK, markeredgecolor=SURFACE,
                                              markersize=7, label=f"{cluster_name} {lab}"))

    # Etiquetas: se crean como texto en coordenadas de datos y luego se separan
    texts = []
    inv = ax.transData.inverted()
    dpi_scale = fig.dpi / 72.0

    for (x, y), name in zip(scores, material_names):
        disp = ax.transData.transform((x, y)) + np.array([6, 6]) * dpi_scale
        px, py = inv.transform(disp)
        texts.append(ax.text(px, py, textwrap.fill(name, 20), color=INK, fontsize=7,
                             fontweight="bold", ha="left", va="bottom", zorder=5,
                             path_effects=HALO))

    for i in shown:
        _, label = _kind_and_label(feature_names[i])
        x, y = tips[i]
        texts.append(ax.text(
            x * 1.05, y * 1.05, textwrap.fill(label, 22),
            color=INK_SECONDARY, fontsize=6.7, zorder=4, path_effects=HALO,
            ha="left" if x >= 0 else "right",
            va="bottom" if y >= 0 else "top",
        ))

    _declutter(fig, ax, texts)

    # Ejes con el % de varianza de cada componente
    ax.set_xlabel(f"PC1 ({ratio[0] * 100:.1f}% de la varianza)",
                  color=INK_SECONDARY, fontsize=10.5, labelpad=8)
    ax.set_ylabel(f"PC2 ({ratio[1] * 100:.1f}% de la varianza)",
                  color=INK_SECONDARY, fontsize=10.5, labelpad=8)

    fig.text(0.10, 0.955, title, color=INK, fontsize=13, fontweight="bold", va="bottom")
    fig.text(
        0.10, 0.915,
        f"PC1 + PC2 explican {(ratio[0] + ratio[1]) * 100:.1f}% de la varianza total · "
        f"flechas: las {len(shown)} dimensiones mejor representadas",
        color=INK_SECONDARY, fontsize=9.5, va="bottom",
    )

    # Estilo recesivo
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9, length=3, color=BASELINE)

    # Leyenda debajo del gráfico (siempre presente: hay más de un tipo de elemento)
    material_handles = cluster_handles or [
        Line2D([0], [0], marker="o", linestyle="", color=INK, markersize=7,
               markeredgecolor=SURFACE, label="Material"),
    ]
    handles = material_handles + [
        Line2D([0], [0], color=COLOR_PROPERTY, lw=2, label="Propiedad"),
        Line2D([0], [0], color=COLOR_APPLICATION, lw=2, label="Aplicación"),
    ]
    legend = fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 5),
                        frameon=False, fontsize=9.5, bbox_to_anchor=(0.53, 0.0))
    for text in legend.get_texts():
        text.set_color(INK_SECONDARY)

    fig.savefig(out_path, facecolor=SURFACE, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)

    return {
        "features": list(feature_names),
        "loadings": loadings,       # (n_features, 2): PC1 y PC2
        "shown_indices": shown,
    }