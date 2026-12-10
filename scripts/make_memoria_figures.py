"""Figuras y cifras derivadas para la memoria (no cambia ningún resultado ni decisión).

Todo lo que la memoria muestra o cita y no estaba ya en ``experiments/`` o ``reports/`` sale de
este script, para que tenga un origen reproducible:

- **Figuras** en ``memoria/figuras/``: ejemplo paso a paso, comparación de segmentaciones,
  una imagen por fuente de datos, nitidez, recortes de rejillas ya versionadas y copias de
  figuras existentes. El origen de cada una (imágenes, filas, semilla) queda en
  ``reports/memoria/figuras.json``.
- **Cifras** en ``reports/memoria/*.json``: valores del ejemplo paso a paso, recuento de
  características, tiempos por imagen de la variante B y acierto por enfermedad de A y B. El de
  B es un **análisis descriptivo a posteriori** sobre predicciones guardadas: no vuelve a
  predecir ni cambia ninguna decisión.

Lee ``data/raw`` (solo lectura), ``data/processed``, ``models/exp2`` y las configuraciones
congeladas; no ajusta nada. Las elecciones al azar usan ``--seed``. Los tiempos solo se miden con
``--only tiempos``: cambian en cada ejecución y la memoria cita los de ``tiempos.json``.

Ejemplos:
    python scripts/make_memoria_figures.py               # todo menos los tiempos
    python scripts/make_memoria_figures.py --only paso_a_paso
    python scripts/make_memoria_figures.py --only tiempos
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
import sklearn
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_segmentation import cpu_name  # noqa: E402

from src import external as ex  # noqa: E402
from src import features as ft  # noqa: E402
from src import inference as inf  # noqa: E402
from src import segmentation as seg  # noqa: E402
from src import training as tr  # noqa: E402

FIG_DIR = REPO_ROOT / "memoria/figuras"
OUT_DIR = REPO_ROOT / "reports/memoria"
EXAMPLE_ID = "pv_aade1d35db21"  # tizón tardío de train del ejemplo paso a paso (cap. 3)

# Mismos colores que la memoria (verdehoja y ámbar de main.tex).
GREEN, AMBER, GREY, DARK = "#2F6B2F", "#9A5B00", "#9A9A9A", "#4D4D4D"
ROLE_COLORS = {"fondo": "#A9B1C4", "hoja (verde)": "#4E9A4E", "hoja (lesión)": "#D9962B"}
NO_DATE = {"CreationDate": None}  # PDF sin fecha: regenerar no cambia el fichero
MAGENTA = (255, 0, 255)  # BGR: hoja perdida o regiones candidatas
YELLOW = (0, 220, 255)  # BGR: contorno de una máscara
DISEASE_ES = {
    "healthy": "sana",
    "bacterial_spot": "mancha bacteriana",
    "early_blight": "tizón temprano",
    "late_blight": "tizón tardío",
    "leaf_mold": "moho foliar",
    "septoria_leaf_spot": "septoriosis",
    "spider_mites": "araña roja",
    "target_spot": "mancha diana",
    "yellow_leaf_curl_virus": "rizado amarillo (TYLCV)",
}
matplotlib.rcParams.update(
    {
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,  # texto editable en el PDF
    }
)


# --------------------------------------------------------------------------- utilidades


def read_json(rel: str) -> dict:
    """Lee un JSON del repositorio (configuraciones congeladas)."""
    return json.loads((REPO_ROOT / rel).read_text())


def configs() -> tuple[dict, dict]:
    """Configuraciones congeladas de segmentación (T03) y características (T04)."""
    return read_json("configs/segmentation.json"), read_json("configs/features.json")


def read_csv(rel: str) -> pd.DataFrame:
    """Lee un CSV del repositorio o detiene el script diciendo cómo regenerarlo."""
    path = REPO_ROOT / rel
    if not path.is_file():
        raise SystemExit(f"Error: falta {rel}. Descarga y prepara los datos según data/README.md.")
    return pd.read_csv(path)


def write_json(name: str, data: dict) -> None:
    """Guarda cifras en ``reports/memoria/<name>``."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = {"generado_con": "python scripts/make_memoria_figures.py"} | data
    (OUT_DIR / name).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def save_jpg(name: str, image: np.ndarray) -> None:
    """Guarda una figura de imágenes en ``memoria/figuras/``."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(FIG_DIR / name), image, [cv2.IMWRITE_JPEG_QUALITY, 92])


def hstack_tiles(tiles: list[np.ndarray], gap: int = 6) -> np.ndarray:
    """Une imágenes del mismo alto en una fila, separadas por franjas blancas."""
    sep = np.full((tiles[0].shape[0], gap, 3), 255, np.uint8)
    out = [tiles[0]]
    for tile in tiles[1:]:
        out += [sep, tile]
    return np.hstack(out)


def center_square(image: np.ndarray, side: int = 320) -> np.ndarray:
    """Recorte cuadrado central reducido a ``side`` píxeles (``INTER_AREA``, como el pipeline)."""
    h, w = image.shape[:2]
    s = min(h, w)
    y, x = (h - s) // 2, (w - s) // 2
    return cv2.resize(image[y : y + s, x : x + s], (side, side), interpolation=cv2.INTER_AREA)


def outline(image: np.ndarray, mask: np.ndarray, color: tuple, thickness: int = 1) -> np.ndarray:
    """Copia de ``image`` con el contorno exterior de ``mask`` dibujado."""
    out = image.copy()
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, contours, -1, color, thickness)
    return out


def paint(image: np.ndarray, region: np.ndarray, color: tuple) -> np.ndarray:
    """Copia de ``image`` con los píxeles de ``region`` (booleana) pintados de ``color``."""
    out = image.copy()
    out[region] = color
    return out


def darken_outside(image: np.ndarray, mask: np.ndarray, factor: float = 0.35) -> np.ndarray:
    """Oscurece lo que queda fuera de la máscara para que se vea qué conserva."""
    out = image.copy()
    out[mask == 0] = (out[mask == 0] * factor).astype(np.uint8)
    return out


def lost_fraction(leaf: np.ndarray, other: np.ndarray) -> float:
    """Fracción de los píxeles de ``leaf`` que ``other`` deja fuera (0 si ``leaf`` está vacía)."""
    inside = leaf > 0
    return float((inside & (other == 0)).sum() / inside.sum()) if inside.any() else 0.0


def hex_to_bgr(color: str) -> tuple[int, int, int]:
    """``#RRGGBB`` → tupla BGR de OpenCV."""
    r, g, b = (int(color[i : i + 2], 16) for i in (1, 3, 5))
    return b, g, r


def comma(value: float, decimals: int = 3) -> str:
    """Número con coma decimal y signo menos tipográfico, como en el texto de la memoria."""
    return f"{value:.{decimals}f}".replace(".", ",").replace("-", "−")


def kmeans_clusters(
    image_bgr: np.ndarray, k: int, border_share: float, features: str, seed: int, sample: int = 4000
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Etiquetas, centros (a*, b* con signo), papel y fracción de borde de cada clúster.

    ``seg.segment_kmeans`` solo devuelve la máscara y para dibujar los clústeres hacen falta las
    etiquetas, así que aquí se repiten sus pasos (Tema 5: clustering) y el ``assert`` comprueba
    que la máscara coincide con la del pipeline congelado. Papel: «fondo» si el clúster cumple la
    regla del borde; entre los de hoja, «hoja (verde)» el de a* más negativo y «hoja (lesión)» el
    resto.
    """
    if features != "ab":
        raise ValueError("el ejemplo solo dibuja el plano (a*, b*)")
    h, w = image_bgr.shape[:2]
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    ab = np.ascontiguousarray(lab[:, 1:])
    rng = np.random.default_rng(seed)
    fit = ab[rng.choice(len(ab), size=min(sample, len(ab)), replace=False)]
    cv2.setRNGSeed(seed)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    _, _, centers = cv2.kmeans(fit, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    labels = np.argmin(((ab[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2), axis=1)
    labels = labels.reshape(h, w)
    border = np.concatenate([labels[0], labels[-1], labels[1:-1, 0], labels[1:-1, -1]])
    share = np.bincount(border, minlength=k) / len(border)
    background = (share >= border_share) | (share == share.max())
    expected = seg.segment_kmeans(image_bgr, k, border_share, features, sample, seed)
    assert np.array_equal(seg.to_mask(~background[labels]), expected), "K-means no coincide"
    leaf = [i for i in range(k) if not background[i]]
    green = min(leaf, key=lambda i: centers[i, 0]) if leaf else -1
    roles = [
        "fondo" if background[i] else "hoja (verde)" if i == green else "hoja (lesión)"
        for i in range(k)
    ]
    return labels, centers - 128.0, roles, share


def recall_by_disease(pred: pd.DataFrame) -> list[dict]:
    """Acierto por ``disease_name``: recall de cada enfermedad y, en ``healthy``, especificidad.

    Mismo cálculo que la tabla «elegido» de ``scripts/report_classification.py``: proporción de
    predicciones correctas por enfermedad, con su soporte.
    """
    correct = (pred["y_true"] == pred["y_pred"]).groupby(pred["disease_name"])
    return [
        {"disease_name": d, "n": int(n), "recall": float(r)}
        for (d, n), r in zip(correct.size().items(), correct.mean(), strict=True)
    ]


# --------------------------------------------------------------------------- figuras


def task_paso_a_paso(args: argparse.Namespace, prov: dict) -> None:
    """Ejemplo paso a paso (cap. 3): un tizón tardío de train a lo largo del pipeline congelado."""
    segc, fc = configs()
    row = read_csv("data/metadata.csv").set_index("image_id").loc[EXAMPLE_ID]
    image = seg.read_image(REPO_ROOT / row["image_path"])
    km = segc["methods"]["kmeans"]
    labels, centers, roles, share = kmeans_clusters(
        image, km["k"], km["border_share"], km["features"], km["seed"]
    )
    mask = ft.leaf_mask(image, segc)  # K-means + postprocesado, como en el pipeline
    green = seg.postprocess(
        seg.segment_hsv_green(image, **segc["methods"]["hsv_green"]), segc["postprocess_kernel"]
    )
    spots = ft.spot_mask(image, ft.prepare_mask(image, mask, fc["mask_variant"]), fc)
    feats = ft.extract_features(image, mask, fc)
    ext = read_json("configs/external.json")  # rangos de «no concluyente» y variante B
    variant = ext["variants"]["B"]
    pred = inf.predict_variant(
        {"features": feats},
        inf.load_pipeline(variant),
        variant["group"],
        ext["inconclusive"]["ranges"],
    )
    palette = np.array([hex_to_bgr(ROLE_COLORS[r]) for r in roles], np.uint8)
    lost = (mask > 0) & (green == 0)
    save_jpg("paso_original.jpg", image)
    cv2.imwrite(str(FIG_DIR / "paso_clusters.png"), palette[labels])
    save_jpg("paso_mascara.jpg", outline(darken_outside(image, mask), mask, YELLOW))
    save_jpg("paso_umbral_verde.jpg", outline(paint(image, lost, MAGENTA), mask, YELLOW))
    save_jpg("paso_manchas.jpg", paint(darken_outside(image, mask), spots > 0, MAGENTA))
    plot_kmeans_ab(image, labels, centers, roles, args.seed, FIG_DIR / "kmeans_ab.pdf")
    for name in (
        "paso_original.jpg",
        "paso_clusters.png",
        "paso_mascara.jpg",
        "paso_umbral_verde.jpg",
        "paso_manchas.jpg",
        "kmeans_ab.pdf",
    ):
        prov[name] = {"origen": row["image_path"], "image_id": EXAMPLE_ID}
    write_json(
        "paso_a_paso.json",
        {
            "imagen": {
                "image_id": EXAMPLE_ID,
                "image_path": row["image_path"],
                "split": row["split"],
                "in_subset": bool(row["in_subset"]),
                "disease_name": row["disease_name"],
            },
            "kmeans": {
                "centros_ab": [[round(float(v), 2) for v in c] for c in centers],
                "papel": roles,
                "fraccion_del_borde": np.round(share, 4).tolist(),
                "border_share": km["border_share"],
            },
            "leaf_area_frac": feats["leaf_area_frac"],
            "spot_count": int(feats["spot_count"]),
            "spot_area_frac": feats["spot_area_frac"],
            "frac_hoja_perdida_umbral_verde": lost_fraction(mask, green),
            "calidad": {c: feats[c] for c in ex.QUALITY_COLUMNS},
            "rangos_no_concluyente": ext["inconclusive"]["ranges"],
            "prediccion_B": {
                k: pred[k] for k in ("inconclusive", "prediction", "score", "intercept")
            }
            | {"top_contribuciones": pred["top_contributions"]},
            "definiciones": {
                "frac_hoja_perdida_umbral_verde": "píxeles de la máscara K-means + postprocesado "
                "que no están en la del umbral HSV de verde + postprocesado, sobre los primeros",
            },
        },
    )


def plot_kmeans_ab(
    image: np.ndarray,
    labels: np.ndarray,
    centers: np.ndarray,
    roles: list[str],
    seed: int,
    path: Path,
) -> None:
    """Píxeles del ejemplo en el plano (a*, b*) coloreados por clúster, con los centros."""
    ab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).reshape(-1, 3)[:, 1:].astype(float) - 128.0
    pick = np.random.default_rng(seed).choice(len(ab), size=3000, replace=False)
    flat = labels.reshape(-1)[pick]
    fig = Figure(figsize=(3.3, 2.8))
    ax = fig.add_subplot()
    for i, role in enumerate(roles):
        x, y = ab[pick][flat == i].T
        ax.scatter(x, y, s=5, color=ROLE_COLORS[role], alpha=0.7, linewidths=0)
    ax.scatter(*centers.T, marker="x", s=55, color="black", linewidths=1.6)
    ax.set_xlabel("a*   (− verde · + rojo)")
    ax.set_ylabel("b*   (− azul · + amarillo)")
    handles = [  # un elemento por papel, con marcadores de tamaño legible
        Line2D([], [], ls="", marker="o", ms=4, color=ROLE_COLORS[r], label=r)
        for r in dict.fromkeys(roles)
    ]
    handles.append(Line2D([], [], ls="", marker="x", ms=6, mew=1.6, color="black", label="centros"))
    ax.legend(handles=handles, frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, metadata=NO_DATE)


def task_dominios(args: argparse.Namespace, prov: dict) -> None:
    """Una imagen de cada fuente de datos (cap. 1), elegida al azar con la semilla."""
    meta = read_csv("data/metadata.csv")
    pv = meta[(meta["source"] == "plantvillage") & (meta["split"] == "train") & meta["in_subset"]]
    own = read_csv("data/annotations/own_photos.csv")
    own = own[own["label"] == "healthy"]
    taiwan = read_csv("data/taiwan_metadata.csv")
    plantdoc = meta[(meta["source"] == "plantdoc") & (meta["split"] == "external_test")]
    pools = {
        "dom_pv_sana.jpg": pv[pv["binary_label"] == "healthy"],
        "dom_pv_enferma.jpg": pv[pv["binary_label"] == "diseased"],
        "dom_plantdoc.jpg": plantdoc,
        "dom_propia.jpg": own.assign(image_path="data/raw/own/" + own["file"]),
        "dom_taiwan.jpg": taiwan[taiwan["split"] == "external_test"],
    }
    for name, pool in pools.items():
        row = pool.sample(1, random_state=args.seed).iloc[0]
        save_jpg(name, center_square(seg.read_image(REPO_ROOT / row["image_path"])))
        prov[name] = {
            "origen": row["image_path"],
            "etiqueta": row.get("disease_name", row.get("label")),
            "seleccion": f"una al azar (semilla {args.seed}); recorte cuadrado central",
        }


# En val, la diferencia de cobertura no verde media (K-means − umbral verde, ambos con
# postprocesado) es máxima a favor de K-means en el tizón tardío y a favor del umbral en el TYLCV
# (experiments/segmentation/val/summary.md): se muestran esos dos extremos.
SEG_CASES = {"seg_tizon_tardio.jpg": "late_blight", "seg_tylcv.jpg": "yellow_leaf_curl_virus"}
SEG_METHODS = ("kmeans", "hsv_green")


def task_segmentacion(args: argparse.Namespace, prov: dict) -> None:
    """Caso típico de las dos enfermedades extremas de la tabla de P1, con los dos métodos.

    Para cada enfermedad se ordenan sus hojas de val por la diferencia de cobertura no verde
    (K-means − umbral verde) y se muestra la de la posición central (n // 2): un caso típico, no
    elegido a mano. Fila: original | K-means | umbral verde. Magenta: píxeles **no verdes** de la
    referencia (donde suelen estar los síntomas) que el método deja fuera; amarillo: su contorno.
    """
    segc, _ = configs()
    val = seg.select_images(read_csv("data/metadata.csv"), "val", None, args.seed)
    details = {}
    for name, disease in SEG_CASES.items():
        cases = []
        for row in val[val["disease_name"] == disease].itertuples():
            path = REPO_ROOT / row.image_path
            image = seg.read_image(path)
            ref = seg.reference_mask(
                seg.read_image(seg.segmented_path(path)), segc["reference_threshold"]
            )
            non_green = seg.non_green_mask(image, ref, **segc["non_green"])
            masks = {
                m: seg.postprocess(
                    seg.METHODS[m](image, **segc["methods"][m]), segc["postprocess_kernel"]
                )
                for m in SEG_METHODS
            }
            cov = {m: seg.non_green_coverage(masks[m], non_green) for m in SEG_METHODS}
            if not any(np.isnan(v) for v in cov.values()):
                diff = cov["kmeans"] - cov["hsv_green"]
                cases.append((diff, row.image_id, image, non_green, masks, cov))
        cases.sort(key=lambda c: c[0])
        diff, image_id, image, non_green, masks, cov = cases[len(cases) // 2]
        overlays = [
            outline(paint(image, (non_green > 0) & (masks[m] == 0), MAGENTA), masks[m], YELLOW)
            for m in SEG_METHODS
        ]
        save_jpg(name, hstack_tiles([image, *overlays]))
        details[disease] = {
            "image_id": image_id,
            "n_hojas_val": len(cases),
            "diferencia_caso_mostrado": diff,
            "diferencia_media": float(np.mean([c[0] for c in cases])),
            "cobertura_no_verde_caso_mostrado": cov,
        }
        prov[name] = {
            "origen": "data/raw/plantvillage, val del subconjunto",
            "image_id": image_id,
            "seleccion": "hoja central al ordenar por diferencia de cobertura no verde",
        }
    write_json("segmentacion_ejemplos.json", {"casos": details})


# Filas de reference_examples.jpg (T03): 0–3, referencia mucho menor que K-means (recortes);
# 4–7, mucho mayor (fondo o sombra incluidos). Cada fila: color | segmented | referencia.
# Elegidas para cubrir los cuatro defectos documentados: necrosis oscura perdida (0), lesión del
# borde recortada (3), hoja incompleta (1) y fondo azulado incluido (4).
REF_ROWS = {"ref_a.jpg": 0, "ref_b.jpg": 3, "ref_c.jpg": 1, "ref_d.jpg": 4}


def task_referencia(args: argparse.Namespace, prov: dict) -> None:
    """Cuatro filas de la rejilla de defectos de la referencia (train, T03), sin cambiarlas."""
    src = "experiments/segmentation/tuning_train/reference_examples.jpg"
    grid = seg.read_image(REPO_ROOT / src)
    cell = grid.shape[1] // 3
    for name, r in REF_ROWS.items():
        band = grid[r * cell : (r + 1) * cell]
        save_jpg(name, hstack_tiles([band[:, i * cell : (i + 1) * cell] for i in range(3)], 3))
        prov[name] = {"origen": src, "fila": r, "grupo": "menor" if r < 4 else "mayor"}


SPOT_DISEASES = [  # de más a menos área en regiones candidatas (mediana en train)
    "late_blight",
    "early_blight",
    "septoria_leaf_spot",
    "leaf_mold",
    "yellow_leaf_curl_virus",
    "spider_mites",
]


def task_manchas(args: argparse.Namespace, prov: dict) -> None:
    """Regiones candidatas en el caso típico de seis enfermedades (cap. 3).

    Para cada enfermedad se ordenan sus hojas de train por ``spot_area_frac`` (CSV de
    características v1) y se dibuja la de la posición central (n // 2): un caso típico, no elegido
    a mano. Guarda también la mediana por clase, que respalda «detecta tizones y septoriosis,
    apenas clorosis suave».
    """
    segc, fc = configs()
    feats = read_csv("data/processed/features_v1_subset.csv")
    train = feats[(feats["split"] == "train") & ~feats["mask_empty"]]
    meta = read_csv("data/metadata.csv").set_index("image_id")
    tiles, details = [], []
    for disease in SPOT_DISEASES:
        rows = train[train["disease_name"] == disease].sort_values(["spot_area_frac", "image_id"])
        row = rows.iloc[len(rows) // 2]
        image = seg.read_image(REPO_ROOT / meta.loc[row["image_id"], "image_path"])
        mask = ft.leaf_mask(image, segc)
        spots = ft.spot_mask(image, ft.prepare_mask(image, mask, fc["mask_variant"]), fc)
        tiles.append(paint(darken_outside(image, mask), spots > 0, MAGENTA))
        details.append(
            {
                "image_id": row["image_id"],
                "disease_name": disease,
                "spot_area_frac": float(row["spot_area_frac"]),
            }
        )
    save_jpg("manchas_ejemplos.jpg", hstack_tiles(tiles))
    by_class = train.groupby("disease_name")["spot_area_frac"]
    write_json(
        "manchas.json",
        {
            "mediana_spot_area_frac_train": by_class.median().round(4).to_dict(),
            "n_train": by_class.size().to_dict(),
            "casos_mostrados": details,
        },
    )
    prov["manchas_ejemplos.jpg"] = {
        "origen": "data/processed/features_v1_subset.csv (train) y data/raw/plantvillage",
        "imagenes": details,
        "seleccion": "hoja central al ordenar por spot_area_frac dentro de cada enfermedad",
    }


def task_errores(args: argparse.Namespace, prov: dict) -> None:
    """Cuatro falsos negativos y cuatro falsos positivos de B en el test equilibrado (P2).

    Descriptivo: solo dibuja predicciones guardadas. Amarillo: contorno de la hoja; magenta:
    regiones candidatas (no son «dónde mira» el clasificador).
    """
    segc, fc = configs()
    src = (
        "experiments/classification/exp2/test_evaluation/"
        "test_subset__color_manchas__svm_lineal.csv.gz"
    )
    pred = read_csv(src)
    meta = read_csv("data/metadata.csv").set_index("image_id")
    fig = Figure(figsize=(6.3, 3.5))
    axes = fig.subplots(2, 4)
    chosen = []
    for row_axes, truth in zip(axes, (1, 0), strict=True):  # fila superior FN, inferior FP
        errors = pred[(pred["y_true"] == truth) & (pred["y_pred"] != truth)]
        errors = errors.sample(min(4, len(errors)), random_state=args.seed)
        for ax, r in zip(row_axes, errors.itertuples(), strict=False):
            image = seg.read_image(REPO_ROOT / meta.loc[r.image_id, "image_path"])
            mask = ft.leaf_mask(image, segc)
            spots = ft.spot_mask(image, mask, fc)
            tile = outline(paint(image, spots > 0, MAGENTA), mask, YELLOW)
            ax.imshow(cv2.cvtColor(tile, cv2.COLOR_BGR2RGB))
            kind = "FN" if r.y_true else "FP"  # cv2.putText no dibuja tildes: títulos de matplotlib
            ax.set_title(f"{kind} · {DISEASE_ES[r.disease_name]} ({comma(r.score, 2)})", fontsize=7)
            chosen.append({"image_id": r.image_id, "disease": r.disease_name, "score": r.score})
    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG_DIR / "errores_B_test.jpg", dpi=220, pil_kwargs={"quality": 90})
    prov["errores_B_test.jpg"] = {
        "origen": src,
        "seleccion": f"4 FN y 4 FP al azar (semilla {args.seed})",
        "imagenes": chosen,
    }


NITIDEZ_GROUPS = [  # (grupo de exp2, etiqueta, color); todos con svm_lineal
    ("textura", "Textura (22)", GREY),
    ("textura_suavizada", "Textura suavizada, σ = 3 (22)", AMBER),
    ("control_nitidez", "Solo nitidez (1)", AMBER),
    ("manchas", "Manchas (7)", GREY),
    ("color", "Color (43)", GREY),
    ("color_manchas", "B: color + manchas (50)", GREEN),
    ("combinadas", "A: combinadas (72)", DARK),
]


def task_nitidez(args: argparse.Namespace, prov: dict) -> None:
    """Sesgo de nitidez (P3): (a) nitidez por clase en train; (b) BA en test por grupo."""
    feats = read_csv("data/processed/features_v1_subset.csv")
    train = feats[(feats["split"] == "train") & ~feats["mask_empty"]]
    classes = ["healthy"] + sorted(c for c in DISEASE_ES if c != "healthy")
    values = [train.loc[train["disease_name"] == c, "sharpness_laplacian_var"] for c in classes]
    metrics = read_csv("experiments/classification/exp2/metrics.csv")
    test = metrics[(metrics["split"] == "test_subset") & (metrics["model"] == "svm_lineal")]
    test = test.set_index("group")

    fig = Figure(figsize=(6.3, 2.7))
    ax_a, ax_b = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.05, 1]})
    box = ax_a.boxplot(
        [v.clip(lower=1) for v in values],  # escala log: el mínimo posible se lleva a 1
        orientation="horizontal",
        showfliers=False,
        patch_artist=True,
        widths=0.6,
        medianprops={"color": "black"},
    )
    for patch, cls in zip(box["boxes"], classes, strict=True):
        patch.set(facecolor=GREEN if cls == "healthy" else AMBER, alpha=0.55)
    ax_a.set_yticks(range(1, len(classes) + 1), [DISEASE_ES[c] for c in classes])
    ax_a.invert_yaxis()
    ax_a.set_xscale("log")
    ax_a.set_xlabel("varianza del laplaciano (escala log)")
    ax_a.set_title("(a) Nitidez dentro de la hoja (train)", loc="left", fontsize=8)

    for y, (group, _, color) in enumerate(NITIDEZ_GROUPS):
        ba = test.loc[group, "balanced_accuracy"]
        lo, hi = (float(x) for x in test.loc[group, "balanced_accuracy_ci95"][1:-1].split(","))
        ax_b.errorbar(ba, y, xerr=[[ba - lo], [hi - ba]], fmt="o", color=color, ms=4, capsize=2)
        ax_b.text(hi + 0.008, y, comma(ba), va="center", fontsize=7)
    ax_b.set_yticks(range(len(NITIDEZ_GROUPS)), [g[1] for g in NITIDEZ_GROUPS])
    ax_b.invert_yaxis()
    ax_b.set_xlim(0.55, 1.04)
    ax_b.xaxis.set_major_formatter(FuncFormatter(lambda v, _: comma(v, 2)))
    ax_b.set_xlabel("BA, test equilibrado (IC 95 %)")
    ax_b.set_title("(b) SVM lineal por grupo", loc="left", fontsize=8)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(FIG_DIR / "nitidez.pdf", metadata=NO_DATE)
    prov["nitidez.pdf"] = {
        "origen": [
            "data/processed/features_v1_subset.csv (train)",
            "experiments/classification/exp2/metrics.csv (test_subset, svm_lineal)",
        ]
    }
    write_json(
        "nitidez.json",
        {
            "mediana_nitidez_train": {
                c: float(v.median()) for c, v in zip(classes, values, strict=True)
            },
            "n_train": {c: int(len(v)) for c, v in zip(classes, values, strict=True)},
            "ba_test_subset_svm_lineal": {
                g: float(test.loc[g, "balanced_accuracy"]) for g, _, _ in NITIDEZ_GROUPS
            },
        },
    )


PANELS = ("propia_roi.jpg", "propia_mascara.jpg", "propia_regiones.jpg")


def task_propias(args: argparse.Namespace, prov: dict) -> None:
    """Los tres paneles de la salida de ``predict.py`` para ``c01_gris`` (P5), sin texto.

    Las contribuciones del bloque de texto van a una tabla de la memoria. Los paneles son el primer
    tramo continuo de filas con más de un 25 % de píxeles no blancos; dentro de él, cada panel es
    un tramo de columnas con más de un 5 % (los separan columnas blancas; los títulos los pone la
    memoria).
    """
    src = "experiments/own/v1/figures/c01_gris_roi.jpg"
    image = seg.read_image(REPO_ROOT / src)
    ink = (image < 200).any(axis=2)
    top, bottom = first_run(np.flatnonzero(ink.mean(axis=1) > 0.25))
    cols = np.flatnonzero(ink[top:bottom].mean(axis=0) > 0.05)
    runs = np.split(cols, np.flatnonzero(np.diff(cols) > 1) + 1)
    if len(runs) != len(PANELS):
        raise SystemExit(f"Error: se esperaban {len(PANELS)} paneles en {src}, hay {len(runs)}")
    for name, run in zip(PANELS, runs, strict=True):
        save_jpg(name, image[top:bottom, run[0] : run[-1] + 1])
        box = {"filas": [top, bottom], "columnas": [int(run[0]), int(run[-1]) + 1]}
        prov[name] = {"origen": src} | box


def first_run(rows: np.ndarray) -> tuple[int, int]:
    """Inicio y fin (exclusivo) del primer tramo de índices consecutivos."""
    breaks = np.flatnonzero(np.diff(rows) > 1)
    return int(rows[0]), int(rows[breaks[0]] if breaks.size else rows[-1]) + 1


TAIWAN_CELLS = [1, 2, 9, 10]  # celdas de la rejilla 4 × 4 (1 = arriba a la izquierda)


def task_taiwan(args: argparse.Namespace, prov: dict) -> None:
    """Dos errores y dos aciertos de B en ``leaflet + simple`` (P6), de la rejilla de T08."""
    base = "experiments/external/taiwan_v1"
    grid = seg.read_image(REPO_ROOT / base / "grid_B_leaflet_simple.jpg")
    cell = grid.shape[1] // 4
    tiles = []
    for c in TAIWAN_CELLS:
        r, k = divmod(c - 1, 4)
        tiles.append(grid[r * cell : (r + 1) * cell, k * cell : (k + 1) * cell])
    save_jpg("taiwan_leaflet_simple.jpg", hstack_tiles(tiles))
    index = read_csv(f"{base}/grid_index.csv")
    index = index[
        (index["variant"] == "B")
        & (index["leaves"] == "leaflet")
        & (index["background"] == "simple")
        & index["cell"].isin(TAIWAN_CELLS)
    ]
    prov["taiwan_leaflet_simple.jpg"] = {
        "origen": f"{base}/grid_B_leaflet_simple.jpg",
        "celdas": index[["cell", "outcome", "image_id"]].to_dict("records"),
        "atribucion": "Huang y Chang (2020), Mendeley Data, CC BY 4.0",
    }


COPIES = {
    "dominio_plantdoc.png": "experiments/external/plantdoc_v1/domain_shift.png",
    "misma_hoja.jpg": "reports/data/target_spot_leaves.jpg",
}


def task_copias(args: argparse.Namespace, prov: dict) -> None:
    """Copia sin cambios las figuras que ya existen en ``experiments/`` y ``reports/``."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for name, src in COPIES.items():
        shutil.copyfile(REPO_ROOT / src, FIG_DIR / name)
        prov[name] = {"origen": src, "copia": True}


# --------------------------------------------------------------------------- cifras


def task_tiempos(args: argparse.Namespace, prov: dict) -> None:
    """Tiempo por imagen de la variante B, por etapas, en val del subconjunto (PlantVillage).

    Mide lo que hace ``predict.py --auto`` hasta la decisión: normalización, segmentación,
    las 76 características (también la textura, que B no usa) y la clasificación. No incluye
    leer del disco ni dibujar la figura. Las ``--warmup`` primeras pasadas se descartan.
    """
    segc, fc = configs()
    ext = read_json("configs/external.json")
    variant = ext["variants"]["B"]
    pipeline = inf.load_pipeline(variant)
    rows = seg.select_images(read_csv("data/metadata.csv"), "val", None, args.seed)
    images = [seg.read_image(REPO_ROOT / p) for p in rows["image_path"]]
    stages = ["normalizacion", "segmentacion", "caracteristicas", "clasificacion"]
    times = []
    for i, image in enumerate(images[: args.warmup] + images):
        t = [time.perf_counter()]
        small = ex.normalize_size(image, ext["normalization"]["long_side"])
        t.append(time.perf_counter())
        mask = ft.leaf_mask(small, segc)
        t.append(time.perf_counter())
        feats = ft.extract_features(small, mask, fc)
        t.append(time.perf_counter())
        inf.predict_variant(
            {"features": feats}, pipeline, variant["group"], ext["inconclusive"]["ranges"]
        )
        t.append(time.perf_counter())
        if i >= args.warmup:
            times.append(np.diff(t) * 1000)
    ms = pd.DataFrame(times, columns=stages)
    ms["total"] = ms.sum(axis=1)
    write_json(
        "tiempos.json",
        {
            "n_imagenes": len(images),
            "datos": "val del subconjunto de PlantVillage (256 × 256 px)",
            "calentamiento_descartado": args.warmup,
            "cpu": cpu_name(),
            "python": platform.python_version(),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "hilos_opencv": cv2.getNumThreads(),
            "ms_por_imagen": {
                c: {"media": round(ms[c].mean(), 2), "mediana": round(ms[c].median(), 2)}
                for c in ms.columns
            },
            "nota": "sin lectura de disco ni figura; características = las 76 de v1",
        },
    )


def task_recall(args: argparse.Namespace, prov: dict) -> None:
    """Acierto por enfermedad de A y B en los dos tests, desde las predicciones guardadas.

    El de A reproduce ``evaluation.md``; el de B es descriptivo a posteriori (decisión 6 de la
    memoria): no cambia ninguna decisión.
    """
    base = "experiments/classification/exp2/test_evaluation"
    out = {}
    for variant, group in (("A", "combinadas"), ("B", "color_manchas")):
        for split in ("test_subset", "test_test_full"):
            src = f"{base}/{split}__{group}__svm_lineal.csv.gz"
            out.setdefault(variant, {})[split] = {
                "origen": src,
                "por_enfermedad": recall_by_disease(read_csv(src)),
            }
    write_json("recall_enfermedad.json", {"variantes": out})


def task_caracteristicas(args: argparse.Namespace, prov: dict) -> None:
    """Recuento de características por familia: son 76 más el indicador ``mask_empty``."""
    segc, fc = configs()
    row = read_csv("data/metadata.csv").set_index("image_id").loc[EXAMPLE_ID]
    image = seg.read_image(REPO_ROOT / row["image_path"])
    mask = ft.leaf_mask(image, segc)
    feats = ft.extract_features(image, mask, fc)
    families = {
        "calidad": list(ft.quality_features(mask)),
        "diagnostico": list(ft.sharpness_feature(image, mask)),
        "color": tr.FEATURE_GROUPS["color"],
        "textura": tr.FEATURE_GROUPS["textura"],
        "manchas": tr.FEATURE_GROUPS["manchas"],
    }
    names = [n for family in families.values() for n in family]
    assert sorted(names) == sorted(k for k in feats if k != "mask_empty"), "familias incompletas"
    write_json(
        "caracteristicas.json",
        {
            "por_familia": {k: len(v) for k, v in families.items()},
            "total": len(names),
            "indicador_aparte": "mask_empty",
            "variante_A_combinadas": len(tr.FEATURE_GROUPS["combinadas"]),
            "variante_B_color_manchas": len(tr.FEATURE_GROUPS["color_manchas"]),
        },
    )


TASKS = {
    "paso_a_paso": task_paso_a_paso,
    "dominios": task_dominios,
    "segmentacion": task_segmentacion,
    "referencia": task_referencia,
    "manchas": task_manchas,
    "errores": task_errores,
    "nitidez": task_nitidez,
    "propias": task_propias,
    "taiwan": task_taiwan,
    "copias": task_copias,
    "tiempos": task_tiempos,
    "recall": task_recall,
    "caracteristicas": task_caracteristicas,
}


def main(argv: list[str] | None = None) -> int:
    """Ejecuta las tareas pedidas (todas menos ``tiempos`` por defecto) y actualiza el origen."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--only", nargs="+", choices=list(TASKS), help="tareas (por defecto, todas menos tiempos)"
    )
    parser.add_argument("--seed", type=int, default=42, help="semilla de las elecciones al azar")
    parser.add_argument("--warmup", type=int, default=5, help="pasadas descartadas en tiempos")
    args = parser.parse_args(argv)
    prov_path = OUT_DIR / "figuras.json"
    prov = json.loads(prov_path.read_text()) if prov_path.is_file() else {}
    prov.pop("generado_con", None)
    for name in args.only or [t for t in TASKS if t != "tiempos"]:
        print(f"· {name}")
        TASKS[name](args, prov)
    write_json("figuras.json", dict(sorted(prov.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
