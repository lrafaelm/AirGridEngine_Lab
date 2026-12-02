"""Hito 4 de AirGrid Engine Lab: generacion nativa de DSM, MDT y Ortomosaico GeoTIFF."""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import laspy
import numpy as np
import rasterio
from rasterio.crs import CRS as RasterioCRS
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from scipy import ndimage

from georef_utils import cargar_gcps_csv, guardar_json_atomico, to_ascii_clean


ROOT_DIR = Path(__file__).resolve().parent.parent
SALIDAS_DIR = ROOT_DIR / "salidas"
NODATA_F32 = -9999.0


def localizar_ultimo_hito3() -> Path | None:
    """Localiza la salida valida mas reciente de Hito 3 en salidas/."""
    if not SALIDAS_DIR.is_dir():
        return None
    candidatos = sorted(
        [
            p
            for p in SALIDAS_DIR.iterdir()
            if p.is_dir()
            and p.name.startswith("hito3_mvs_")
            and (p / "nube_densa_utm.las").is_file()
            and (p / "metricas_airgrid.json").is_file()
        ],
        key=lambda p: p.name,
        reverse=True,
    )
    return candidatos[0] if candidatos else None


def generar_dsm_desde_las(
    las_path: Path,
    gsd_m: float,
    max_hueco_px: int = 8,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Rasteriza la nube densa LAS a un DSM float32 con relleno controlado de huecos."""
    las = laspy.read(str(las_path))
    xs = np.asarray(las.x, dtype=np.float64)
    ys = np.asarray(las.y, dtype=np.float64)
    zs = np.asarray(las.z, dtype=np.float64)

    if len(xs) == 0:
        raise RuntimeError("La nube densa LAS no contiene puntos.")

    x_min = float(np.floor(np.min(xs) / gsd_m) * gsd_m)
    x_max = float(np.ceil(np.max(xs) / gsd_m) * gsd_m)
    y_min = float(np.floor(np.min(ys) / gsd_m) * gsd_m)
    y_max = float(np.ceil(np.max(ys) / gsd_m) * gsd_m)

    width = max(1, int(round((x_max - x_min) / gsd_m)))
    height = max(1, int(round((y_max - y_min) / gsd_m)))

    cols = np.clip(((xs - x_min) / gsd_m).astype(np.int32), 0, width - 1)
    rows = np.clip(((y_max - ys) / gsd_m).astype(np.int32), 0, height - 1)

    dsm = np.full((height, width), -np.inf, dtype=np.float32)
    np.maximum.at(dsm, (rows, cols), zs.astype(np.float32))

    valid_raw = np.isfinite(dsm)
    celdas_con_puntos = int(np.sum(valid_raw))

    # Suavizado ligero de outliers aislados antes de rellenar micro-huecos
    dsm_filled = dsm.copy()
    dsm_filled[~valid_raw] = np.nan

    # Mascara valida: cierre morfologico + relleno de huecos internos cerrados (agua, tejados, bosque)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (max_hueco_px * 2 + 1, max_hueco_px * 2 + 1)
    )
    valid_closed = cv2.morphologyEx(
        valid_raw.astype(np.uint8), cv2.MORPH_CLOSE, kernel
    ).astype(bool)
    valid_closed = ndimage.binary_fill_holes(valid_closed)

    huecos = valid_closed & (~valid_raw)
    if np.any(huecos):
        _, indices = ndimage.distance_transform_edt(~valid_raw, return_indices=True)
        dsm_filled[huecos] = dsm[indices[0][huecos], indices[1][huecos]]

    dsm_out = np.where(valid_closed & np.isfinite(dsm_filled), dsm_filled, NODATA_F32).astype(
        np.float32
    )

    valid_vals = dsm_out[dsm_out != NODATA_F32]
    info = {
        "x_min": x_min,
        "y_max": y_max,
        "width": width,
        "height": height,
        "gsd_m": gsd_m,
        "celdas_con_puntos": celdas_con_puntos,
        "celdas_validas_dsm": int(len(valid_vals)),
        "z_min_m": round(float(np.min(valid_vals)), 3) if len(valid_vals) else None,
        "z_max_m": round(float(np.max(valid_vals)), 3) if len(valid_vals) else None,
    }
    return dsm_out, info


def generar_mdt_desde_dsm(
    dsm: np.ndarray,
    gsd_m: float,
    radio_apertura_m: float = 3.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Genera un MDT (terreno desnudo) mediante filtrado morfologico progresivo sobre el DSM."""
    valid = dsm != NODATA_F32
    if not np.any(valid):
        raise RuntimeError("El DSM no tiene celdas validas para generar MDT.")

    # Rellenar temporalmente nodata con vecino mas cercano para evitar artefactos en bordes
    _, idx = ndimage.distance_transform_edt(~valid, return_indices=True)
    dsm_cont = dsm[idx[0], idx[1]].astype(np.float32)

    radio_px = max(3, int(round(radio_apertura_m / gsd_m)))
    # Evitar kernels gigantes en GSD muy finos haciendo apertura en escala reducida si radio_px > 25
    if radio_px > 25:
        factor = radio_px / 20.0
        w_s = max(8, int(round(dsm_cont.shape[1] / factor)))
        h_s = max(8, int(round(dsm_cont.shape[0] / factor)))
        dsm_small = cv2.resize(dsm_cont, (w_s, h_s), interpolation=cv2.INTER_AREA)
        k_s = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
        opened_small = cv2.morphologyEx(dsm_small, cv2.MORPH_OPEN, k_s)
        base_terreno = cv2.resize(
            opened_small,
            (dsm_cont.shape[1], dsm_cont.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )
    else:
        k_sz = radio_px * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
        base_terreno = cv2.morphologyEx(dsm_cont, cv2.MORPH_OPEN, kernel)

    # Identificar celdas cercanas al suelo (umbral altura sobre superficie abierta <= 0.6 m)
    diff_altura = dsm_cont - base_terreno
    es_terreno = valid & (diff_altura <= 0.6)
    porcentaje_terreno = round(
        (float(np.sum(es_terreno)) / float(np.sum(valid))) * 100.0, 2
    )

    # Suavizado gaussiano leve sobre el terreno estimado para continuidad topografica
    mdt_suave = cv2.GaussianBlur(base_terreno, (0, 0), sigmaX=1.5, sigmaY=1.5)
    # No superar nunca al DSM original en celdas de terreno
    mdt_suave = np.minimum(mdt_suave, dsm_cont)
    mdt = np.where(valid, mdt_suave, NODATA_F32).astype(np.float32)

    vals = mdt[valid]
    return mdt, {
        "radio_apertura_m": radio_apertura_m,
        "porcentaje_celdas_terreno": porcentaje_terreno,
        "z_min_m": round(float(np.min(vals)), 3),
        "z_max_m": round(float(np.max(vals)), 3),
    }


def escribir_geotiff_float32(
    ruta: Path,
    matriz: np.ndarray,
    x_min: float,
    y_max: float,
    gsd_m: float,
    epsg: int,
) -> None:
    """Guarda un raster float32 de 1 banda como GeoTIFF LZW con CRS embebido."""
    transform = from_origin(x_min, y_max, gsd_m, gsd_m)
    with rasterio.open(
        str(ruta),
        "w",
        driver="GTiff",
        height=matriz.shape[0],
        width=matriz.shape[1],
        count=1,
        dtype="float32",
        crs=RasterioCRS.from_epsg(epsg),
        transform=transform,
        nodata=NODATA_F32,
        compress="lzw",
        tiled=True,
    ) as dst:
        dst.write(matriz, 1)
        if min(matriz.shape[0], matriz.shape[1]) >= 256:
            dst.build_overviews([2, 4, 8, 16], Resampling.average)
            dst.update_tags(ns="rio_overview", resampling="average")


def escribir_preview_elevacion(ruta_png: Path, matriz: np.ndarray, max_lado: int = 1600) -> None:
    """Genera una vista previa PNG coloreada con sombreado del DSM/MDT."""
    valid = matriz != NODATA_F32
    if not np.any(valid):
        return
    vals = matriz[valid]
    p2, p98 = np.percentile(vals, [2, 98])
    denom = max(1e-3, float(p98 - p2))
    norm = np.clip((matriz - p2) / denom, 0.0, 1.0)
    gray = (norm * 255.0).astype(np.uint8)
    color = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
    color[~valid] = (20, 20, 20)

    h, w = color.shape[:2]
    escala = min(1.0, max_lado / float(max(h, w)))
    if escala < 1.0:
        color = cv2.resize(
            color, (int(w * escala), int(h * escala)), interpolation=cv2.INTER_AREA
        )
    cv2.imwrite(str(ruta_png), color)


def generar_ortomosaico_true_ortho(
    dsm: np.ndarray,
    dsm_info: dict[str, Any],
    sparse_geo_dir: Path,
    image_dir: Path,
    offset_utm: dict[str, float],
    ortho_gsd_m: float,
    epsg: int,
    ortho_tif_path: Path,
    ortho_png_path: Path,
) -> dict[str, Any]:
    """Genera un True Orthomosaic GeoTIFF proyectando el DSM sobre las camaras calibradas."""
    import pycolmap  # type: ignore[import-not-found]

    recon = pycolmap.Reconstruction(str(sparse_geo_dir))
    if recon.num_reg_images() == 0:
        raise RuntimeError("sparse_geo no tiene camaras registradas para ortoproyeccion.")

    x_min = float(dsm_info["x_min"])
    y_max = float(dsm_info["y_max"])
    dsm_gsd = float(dsm_info["gsd_m"])
    dsm_h, dsm_w = dsm.shape

    x_max = x_min + dsm_w * dsm_gsd
    y_min = y_max - dsm_h * dsm_gsd

    ortho_w = max(1, int(round((x_max - x_min) / ortho_gsd_m)))
    ortho_h = max(1, int(round((y_max - y_min) / ortho_gsd_m)))

    # Remuestrear DSM a la malla exacta del ortomosaico
    valid_dsm = (dsm != NODATA_F32).astype(np.uint8)
    dsm_for_resize = np.where(dsm != NODATA_F32, dsm, 0.0).astype(np.float32)
    if (ortho_h, ortho_w) != (dsm_h, dsm_w):
        dsm_ortho = cv2.resize(dsm_for_resize, (ortho_w, ortho_h), interpolation=cv2.INTER_LINEAR)
        valid_ortho = cv2.resize(valid_dsm, (ortho_w, ortho_h), interpolation=cv2.INTER_NEAREST) > 0
    else:
        dsm_ortho = dsm_for_resize
        valid_ortho = valid_dsm > 0

    e0 = float(offset_utm["easting_0"])
    n0 = float(offset_utm["northing_0"])
    z0 = float(offset_utm["altitud_0"])

    # Coordenadas locales UTM (matching sparse_geo) de cada fila/columna
    xs_local_1d = (x_min + (np.arange(ortho_w, dtype=np.float64) + 0.5) * ortho_gsd_m) - e0
    ys_local_1d = (y_max - (np.arange(ortho_h, dtype=np.float64) + 0.5) * ortho_gsd_m) - n0

    # Buffers de salida (BGR en OpenCV -> luego RGB en GeoTIFF) + mejor puntuacion nadir
    ortho_bgr = np.zeros((ortho_h, ortho_w, 3), dtype=np.uint8)
    ortho_alpha = np.zeros((ortho_h, ortho_w), dtype=np.uint8)
    best_dist2 = np.full((ortho_h, ortho_w), np.inf, dtype=np.float32)

    camaras_usadas = 0
    for img in recon.images.values():
        img_path = image_dir / img.name
        if not img_path.is_file():
            continue

        cam = recon.cameras[img.camera_id]
        cfw = img.cam_from_world().matrix()  # (3, 4)
        rot = cfw[:, :3]
        trans = cfw[:, 3]
        cam_center = np.asarray(img.projection_center(), dtype=np.float64)

        # Estimar radio de huella en el terreno considerando relieve pronunciado
        z_ref_low = float(np.percentile(dsm_ortho[valid_ortho], 5)) - z0
        alt_vuelo = max(40.0, abs(float(cam_center[2]) - z_ref_low))
        radio_m = alt_vuelo * 1.40

        c0 = max(0, int(math.floor((cam_center[0] - radio_m - (x_min - e0)) / ortho_gsd_m)))
        c1 = min(ortho_w, int(math.ceil((cam_center[0] + radio_m - (x_min - e0)) / ortho_gsd_m)))
        r0 = max(0, int(math.floor(((y_max - n0) - (cam_center[1] + radio_m)) / ortho_gsd_m)))
        r1 = min(ortho_h, int(math.ceil(((y_max - n0) - (cam_center[1] - radio_m)) / ortho_gsd_m)))
        if c1 <= c0 or r1 <= r0:
            continue

        sub_valid = valid_ortho[r0:r1, c0:c1]
        if not np.any(sub_valid):
            continue

        gx, gy = np.meshgrid(xs_local_1d[c0:c1], ys_local_1d[r0:r1])
        gz = dsm_ortho[r0:r1, c0:c1].astype(np.float64) - z0

        # Distancia planimetrica al nadir de la camara (menor = mejor verticalidad)
        dx_c = gx - cam_center[0]
        dy_c = gy - cam_center[1]
        dist2 = (dx_c * dx_c + dy_c * dy_c).astype(np.float32)

        sub_best = best_dist2[r0:r1, c0:c1]
        candidatos = sub_valid & (dist2 < sub_best)
        if not np.any(candidatos):
            continue

        rr, cc = np.nonzero(candidatos)
        pts_w = np.stack([gx[rr, cc], gy[rr, cc], gz[rr, cc]], axis=1)
        pts_c = pts_w @ rot.T + trans

        delante = pts_c[:, 2] > 1.0
        if not np.any(delante):
            continue
        rr = rr[delante]
        cc = cc[delante]
        pts_c = pts_c[delante]

        uv = cam.img_from_cam(pts_c)
        u = uv[:, 0]
        v = uv[:, 1]

        margen = 8.0
        dentro = (
            np.isfinite(u)
            & np.isfinite(v)
            & (u >= margen)
            & (u < cam.width - margen)
            & (v >= margen)
            & (v < cam.height - margen)
        )
        if not np.any(dentro):
            continue

        rr = rr[dentro]
        cc = cc[dentro]
        u_f = u[dentro].astype(np.float32)
        v_f = v[dentro].astype(np.float32)

        foto_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if foto_bgr is None:
            continue

        # Muestreo bilineal rapido en OpenCV por bloques (< SHRT_MAX=32767)
        n_samp = len(u_f)
        sampled = np.empty((n_samp, 3), dtype=np.uint8)
        bloque = 16384
        for i0 in range(0, n_samp, bloque):
            i1 = min(n_samp, i0 + bloque)
            sampled[i0:i1] = cv2.remap(
                foto_bgr,
                u_f[i0:i1].reshape(-1, 1),
                v_f[i0:i1].reshape(-1, 1),
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
            ).reshape(-1, 3)

        ortho_bgr[r0 + rr, c0 + cc] = sampled
        ortho_alpha[r0 + rr, c0 + cc] = 255
        best_dist2[r0 + rr, c0 + cc] = dist2[rr, cc]
        camaras_usadas += 1

    # Guardar GeoTIFF RGBA (4 bandas: R, G, B, Alpha) con CRS UTM embebido
    ortho_rgb = cv2.cvtColor(ortho_bgr, cv2.COLOR_BGR2RGB)
    transform = from_origin(x_min, y_max, ortho_gsd_m, ortho_gsd_m)
    with rasterio.open(
        str(ortho_tif_path),
        "w",
        driver="GTiff",
        height=ortho_h,
        width=ortho_w,
        count=4,
        dtype="uint8",
        crs=RasterioCRS.from_epsg(epsg),
        transform=transform,
        compress="lzw",
        tiled=True,
    ) as dst:
        dst.write(ortho_rgb[:, :, 0], 1)
        dst.write(ortho_rgb[:, :, 1], 2)
        dst.write(ortho_rgb[:, :, 2], 3)
        dst.write(ortho_alpha, 4)
        if min(ortho_h, ortho_w) >= 256:
            dst.build_overviews([2, 4, 8, 16], Resampling.average)
            dst.update_tags(ns="rio_overview", resampling="average")

    # Preview PNG reducido para visualizacion inmediata
    escala = min(1.0, 2000.0 / float(max(ortho_h, ortho_w)))
    prev = ortho_bgr
    if escala < 1.0:
        prev = cv2.resize(
            ortho_bgr,
            (int(ortho_w * escala), int(ortho_h * escala)),
            interpolation=cv2.INTER_AREA,
        )
    cv2.imwrite(str(ortho_png_path), prev)

    pixeles_pintados = int(np.sum(ortho_alpha > 0))
    pixeles_validos_dsm = int(np.sum(valid_ortho))
    cobertura_pct = (
        round((pixeles_pintados / float(pixeles_validos_dsm)) * 100.0, 2)
        if pixeles_validos_dsm > 0
        else 0.0
    )

    return {
        "width_px": ortho_w,
        "height_px": ortho_h,
        "gsd_cm": round(ortho_gsd_m * 100.0, 2),
        "camaras_proyectadas": camaras_usadas,
        "cobertura_sobre_dsm_pct": cobertura_pct,
    }


def evaluar_gcps_en_dsm(
    gcps: list[dict[str, Any]],
    dsm: np.ndarray,
    dsm_info: dict[str, Any],
) -> dict[str, Any]:
    """Evalua el error vertical (RMSE Z) de puntos de control GCP contra el DSM generado."""
    x_min = float(dsm_info["x_min"])
    y_max = float(dsm_info["y_max"])
    gsd_m = float(dsm_info["gsd_m"])
    h, w = dsm.shape

    errores_z: list[float] = []
    detalle: list[dict[str, Any]] = []
    for g in gcps:
        col = int(round((g["easting"] - x_min) / gsd_m))
        row = int(round((y_max - g["northing"]) / gsd_m))
        if 0 <= row < h and 0 <= col < w:
            z_dsm = float(dsm[row, col])
            if z_dsm != NODATA_F32:
                dz = z_dsm - g["z_m"]
                errores_z.append(dz)
                detalle.append(
                    {"id": g["id"], "z_gcp_m": g["z_m"], "z_dsm_m": round(z_dsm, 3), "dz_m": round(dz, 4)}
                )

    if not errores_z:
        return {"gcps_evaluados": 0, "rmse_z_m": None, "detalle": []}

    arr = np.array(errores_z, dtype=np.float64)
    return {
        "gcps_evaluados": len(errores_z),
        "rmse_z_m": round(float(np.sqrt(np.mean(arr ** 2))), 4),
        "sesgo_medio_z_m": round(float(np.mean(arr)), 4),
        "error_max_z_m": round(float(np.max(np.abs(arr))), 4),
        "detalle": detalle,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hito 4 AirGrid Engine: genera DSM, MDT y Ortomosaico GeoTIFF nativos."
    )
    parser.add_argument(
        "--mvs-dir",
        default=None,
        help="Carpeta de salida del Hito 3 (defecto: ultimo salidas/hito3_mvs_*).",
    )
    parser.add_argument(
        "--gsd-cm",
        type=float,
        default=10.0,
        help="Resolucion GSD del DSM y MDT en cm/px (defecto: 10.0).",
    )
    parser.add_argument(
        "--ortho-gsd-cm",
        type=float,
        default=10.0,
        help="Resolucion GSD del Ortomosaico en cm/px (defecto: 10.0).",
    )
    parser.add_argument(
        "--radio-mdt-m",
        type=float,
        default=3.0,
        help="Radio de apertura morfologica en metros para filtrado de MDT (defecto: 3.0).",
    )
    parser.add_argument(
        "--gcps",
        default=None,
        help="Ruta opcional a CSV de puntos de control GCP para evaluacion vertical.",
    )
    parser.add_argument(
        "--salida",
        default=None,
        help="Carpeta de salida explicita (defecto: salidas/hito4_gis_<timestamp>).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    mvs_dir = Path(args.mvs_dir).resolve() if args.mvs_dir else localizar_ultimo_hito3()
    if mvs_dir is None or not mvs_dir.is_dir():
        print("[ERROR] No se encontro salida valida del Hito 3. Ejecute src/hito3_mvs_densa.py primero.")
        return 1

    mvs_meta_path = mvs_dir / "metricas_airgrid.json"
    las_path = mvs_dir / "nube_densa_utm.las"
    if not mvs_meta_path.is_file() or not las_path.is_file():
        print(f"[ERROR] Faltan metricas_airgrid.json o nube_densa_utm.las en: {mvs_dir}")
        return 1

    with mvs_meta_path.open("r", encoding="utf-8") as fh:
        mvs_meta = json.load(fh)

    epsg = int(mvs_meta["epsg"])
    crs = str(mvs_meta["crs"])
    offset_utm = mvs_meta["offset_utm"]
    sfm_dir = Path(mvs_meta["origen_sfm"])
    sparse_geo_dir = sfm_dir / "sparse_geo"
    image_dir = Path(mvs_meta["carpeta_entrada"])

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.salida).resolve() if args.salida else (SALIDAS_DIR / f"hito4_gis_{timestamp}")
    output_dir.mkdir(parents=True, exist_ok=True)

    dsm_tif = output_dir / "dsm_utm.tif"
    mdt_tif = output_dir / "mdt_utm.tif"
    ortho_tif = output_dir / "ortomosaico_utm.tif"
    dsm_png = output_dir / "dsm_preview.png"
    mdt_png = output_dir / "mdt_preview.png"
    ortho_png = output_dir / "ortomosaico_preview.png"
    metricas_path = output_dir / "metricas_airgrid.json"

    print("============================================================")
    print("  AIRGRID ENGINE LAB - HITO 4: PRODUCTOS GIS (DSM/MDT/ORTHO)")
    print("============================================================")
    print(f"Origen MVS:     {mvs_dir}")
    print(f"CRS:            {crs}")
    print(f"GSD DSM/MDT:    {args.gsd_cm} cm/px")
    print(f"GSD Ortofoto:   {args.ortho_gsd_cm} cm/px")
    print(f"Salida:         {output_dir}")

    inicio = time.perf_counter()
    tiempos: dict[str, float] = {}

    # 1. DSM
    t0 = time.perf_counter()
    print("[INFO] Generando DSM GeoTIFF desde nube densa LAS...")
    dsm, dsm_info = generar_dsm_desde_las(las_path, gsd_m=args.gsd_cm / 100.0)
    escribir_geotiff_float32(
        dsm_tif, dsm, dsm_info["x_min"], dsm_info["y_max"], dsm_info["gsd_m"], epsg
    )
    escribir_preview_elevacion(dsm_png, dsm)
    tiempos["dsm_seg"] = round(time.perf_counter() - t0, 2)

    # 2. MDT
    t0 = time.perf_counter()
    print("[INFO] Filtrando terreno y generando MDT GeoTIFF...")
    mdt, mdt_info = generar_mdt_desde_dsm(
        dsm, gsd_m=dsm_info["gsd_m"], radio_apertura_m=args.radio_mdt_m
    )
    escribir_geotiff_float32(
        mdt_tif, mdt, dsm_info["x_min"], dsm_info["y_max"], dsm_info["gsd_m"], epsg
    )
    escribir_preview_elevacion(mdt_png, mdt)
    tiempos["mdt_seg"] = round(time.perf_counter() - t0, 2)

    # 3. True Orthomosaic
    t0 = time.perf_counter()
    print("[INFO] Generando Ortomosaico verdadero (True Ortho) GeoTIFF...")
    ortho_info = generar_ortomosaico_true_ortho(
        dsm=dsm,
        dsm_info=dsm_info,
        sparse_geo_dir=sparse_geo_dir,
        image_dir=image_dir,
        offset_utm=offset_utm,
        ortho_gsd_m=args.ortho_gsd_cm / 100.0,
        epsg=epsg,
        ortho_tif_path=ortho_tif,
        ortho_png_path=ortho_png,
    )
    tiempos["ortomosaico_seg"] = round(time.perf_counter() - t0, 2)

    # 4. Evaluacion opcional de GCPs
    gcp_eval: dict[str, Any] | None = None
    if args.gcps:
        gcps = cargar_gcps_csv(Path(args.gcps).resolve(), epsg_destino=epsg)
        gcp_eval = evaluar_gcps_en_dsm(gcps, dsm, dsm_info)

    tiempo_seg = round(time.perf_counter() - inicio, 2)

    metricas: dict[str, Any] = {
        "hito": "hito4_productos_gis",
        "motor": "airgrid_gis_nativo",
        "estado": "ok",
        "crs": crs,
        "epsg": epsg,
        "origen_mvs": str(mvs_dir),
        "tiempo_seg": tiempo_seg,
        "tiempos_etapas_seg": tiempos,
        "dsm": {
            **dsm_info,
            "archivo_tif": to_ascii_clean(str(dsm_tif)),
            "tamano_mb": round(dsm_tif.stat().st_size / (1024 * 1024), 2),
        },
        "mdt": {
            **mdt_info,
            "archivo_tif": to_ascii_clean(str(mdt_tif)),
            "tamano_mb": round(mdt_tif.stat().st_size / (1024 * 1024), 2),
        },
        "ortomosaico": {
            **ortho_info,
            "archivo_tif": to_ascii_clean(str(ortho_tif)),
            "preview_png": to_ascii_clean(str(ortho_png)),
            "tamano_mb": round(ortho_tif.stat().st_size / (1024 * 1024), 2),
        },
        "evaluacion_gcps": gcp_eval,
    }
    guardar_json_atomico(metricas_path, metricas)

    print("============================================================")
    print("  RESUMEN METRICAS AIRGRID (HITO 4 - PRODUCTOS GIS)")
    print("============================================================")
    print(f"Estado:          ok")
    print(f"Tiempo total:    {tiempo_seg} s ({tiempos})")
    print(
        f"DSM GeoTIFF:     {dsm_tif} ({metricas['dsm']['tamano_mb']} MB, "
        f"{dsm_info['width']}x{dsm_info['height']} px)"
    )
    print(
        f"MDT GeoTIFF:     {mdt_tif} ({metricas['mdt']['tamano_mb']} MB, "
        f"terreno={mdt_info['porcentaje_celdas_terreno']}%)"
    )
    print(
        f"Ortomosaico TIF: {ortho_tif} ({metricas['ortomosaico']['tamano_mb']} MB, "
        f"{ortho_info['width_px']}x{ortho_info['height_px']} px, "
        f"cobertura={ortho_info['cobertura_sobre_dsm_pct']}%)"
    )
    print(f"Metricas JSON:   {metricas_path}")
    print("============================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
