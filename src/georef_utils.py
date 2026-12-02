"""Utilidades de georreferenciacion metrica (EXIF/XMP -> UTM, RMSE y LAS 1.4)."""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path
from typing import Any

import laspy
import numpy as np
from PIL import Image
from PIL.ExifTags import IFD
from pyproj import CRS, Transformer


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def to_ascii_clean(value: Any) -> str:
    """Normaliza texto a ASCII puro sin caracteres de control."""
    if value is None:
        return ""
    text = str(value).replace("\x00", " ")
    return " ".join(text.encode("ascii", errors="ignore").decode("ascii").split())


def _parse_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        if isinstance(value, tuple) and len(value) == 2 and value[1] != 0:
            return float(value[0]) / float(value[1])
        return float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _dms_a_decimal(dms: Any, ref: str) -> float | None:
    """Convierte tupla EXIF (grados, minutos, segundos) a grados decimales."""
    if not isinstance(dms, (tuple, list)) or len(dms) != 3:
        return None
    d = _parse_float(dms[0])
    m = _parse_float(dms[1])
    s = _parse_float(dms[2])
    if d is None or m is None or s is None:
        return None
    dec = d + (m / 60.0) + (s / 3600.0)
    if ref.upper() in {"S", "W"}:
        dec = -abs(dec)
    return dec


def _extraer_xmp_gps(ruta: Path) -> tuple[float | None, float | None, float | None]:
    """Extrae lat, lon, altitud absoluta desde bloque XMP drone-dji si existe."""
    try:
        with ruta.open("rb") as fh:
            cabecera = fh.read(131072)
        i0 = cabecera.find(b"<x:xmpmeta")
        i1 = cabecera.find(b"</x:xmpmeta>")
        if i0 == -1 or i1 == -1 or i1 <= i0:
            return None, None, None
        xmp_text = cabecera[i0 : i1 + 12].decode("utf-8", errors="ignore")
        attrs = dict(re.findall(r'([\w:-]+)="([^"]*)"', xmp_text))
        lat = _parse_float(attrs.get("drone-dji:GpsLatitude"))
        lon = _parse_float(
            attrs.get("drone-dji:GpsLongtitude") or attrs.get("drone-dji:GpsLongitude")
        )
        alt = _parse_float(attrs.get("drone-dji:AbsoluteAltitude"))
        return lat, lon, alt
    except Exception:  # noqa: BLE001
        return None, None, None


def _extraer_exif_gps(ruta: Path) -> tuple[float | None, float | None, float | None]:
    """Extrae lat, lon, altitud desde EXIF GPSInfo."""
    try:
        with Image.open(ruta) as img:
            exif = img.getexif()
            if not exif:
                return None, None, None
            gps = exif.get_ifd(IFD.GPSInfo)
            if not gps:
                return None, None, None
            lat_ref = to_ascii_clean(gps.get(1, "N"))
            lon_ref = to_ascii_clean(gps.get(3, "E"))
            lat = _dms_a_decimal(gps.get(2), lat_ref)
            lon = _dms_a_decimal(gps.get(4), lon_ref)
            alt = _parse_float(gps.get(6))
            alt_ref = gps.get(5, 0)
            if alt is not None and alt_ref in (1, b"\x01"):
                alt = -abs(alt)
            return lat, lon, alt
    except Exception:  # noqa: BLE001
        return None, None, None


def extraer_gps_carpeta(carpeta: Path) -> list[dict[str, Any]]:
    """Extrae coordenadas WGS84 (lat, lon, alt) para cada imagen de la carpeta."""
    imagenes = sorted(
        [
            p
            for p in carpeta.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        ],
        key=lambda p: p.name.lower(),
    )
    poses: list[dict[str, Any]] = []
    for ruta in imagenes:
        lat_x, lon_x, alt_x = _extraer_xmp_gps(ruta)
        lat_e, lon_e, alt_e = _extraer_exif_gps(ruta)

        fuente = "ninguna"
        lat = lat_x if lat_x is not None else lat_e
        lon = lon_x if lon_x is not None else lon_e
        alt = alt_x if alt_x is not None else alt_e

        if lat_x is not None and lon_x is not None:
            fuente = "xmp_dji"
        elif lat_e is not None and lon_e is not None:
            fuente = "exif_gps"

        if lat is not None and lon is not None:
            poses.append(
                {
                    "nombre": to_ascii_clean(ruta.name),
                    "lat": float(lat),
                    "lon": float(lon),
                    "alt_m": float(alt) if alt is not None else 0.0,
                    "fuente": fuente,
                }
            )
    return poses


def detectar_epsg_utm(lat: float, lon: float) -> tuple[int, str]:
    """Calcula el codigo EPSG WGS84 / UTM adecuado para una latitud y longitud."""
    zona = int(math.floor((lon + 180.0) / 6.0)) + 1
    zona = max(1, min(60, zona))
    epsg = (32600 + zona) if lat >= 0.0 else (32700 + zona)
    return epsg, f"EPSG:{epsg}"


def proyectar_poses_utm(
    poses: list[dict[str, Any]],
    epsg_forzado: int | None = None,
) -> dict[str, Any]:
    """Proyecta poses WGS84 a UTM y calcula un offset entero local para precision float32."""
    if len(poses) < 3:
        raise ValueError(
            f"Se requieren al menos 3 imagenes con GPS para georreferenciar (encontradas: {len(poses)})."
        )

    lat_media = float(np.mean([p["lat"] for p in poses]))
    lon_media = float(np.mean([p["lon"] for p in poses]))
    if epsg_forzado is not None:
        epsg = int(epsg_forzado)
        crs_codigo = f"EPSG:{epsg}"
    else:
        epsg, crs_codigo = detectar_epsg_utm(lat_media, lon_media)

    transformer = Transformer.from_crs("EPSG:4326", crs_codigo, always_xy=True)

    proyectadas: list[dict[str, Any]] = []
    for p in poses:
        e, n = transformer.transform(p["lon"], p["lat"])
        proyectadas.append(
            {
                "nombre": p["nombre"],
                "lat": p["lat"],
                "lon": p["lon"],
                "easting": float(e),
                "northing": float(n),
                "alt_m": float(p["alt_m"]),
                "fuente": p["fuente"],
            }
        )

    e_media = float(np.mean([p["easting"] for p in proyectadas]))
    n_media = float(np.mean([p["northing"] for p in proyectadas]))
    e0 = float(math.floor(e_media / 100.0) * 100.0)
    n0 = float(math.floor(n_media / 100.0) * 100.0)
    z0 = 0.0

    for p in proyectadas:
        p["x_local"] = p["easting"] - e0
        p["y_local"] = p["northing"] - n0
        p["z_local"] = p["alt_m"] - z0

    return {
        "epsg": epsg,
        "crs": crs_codigo,
        "crs_nombre": to_ascii_clean(CRS.from_epsg(epsg).name),
        "offset_utm": {
            "easting_0": e0,
            "northing_0": n0,
            "altitud_0": z0,
        },
        "poses": proyectadas,
    }


def escribir_ref_images_colmap(
    poses: list[dict[str, Any]],
    ref_txt_path: Path,
) -> Path:
    """Genera el archivo ref_images_path (NAME X Y Z) para colmap model_aligner."""
    with ref_txt_path.open("w", encoding="utf-8") as fh:
        for p in poses:
            fh.write(
                f"{p['nombre']} {p['x_local']:.6f} {p['y_local']:.6f} {p['z_local']:.6f}\n"
            )
    return ref_txt_path


def evaluar_rmse_camaras(
    sparse_geo_dir: Path,
    poses_proyectadas: list[dict[str, Any]],
    residuos_csv_path: Path | None = None,
) -> dict[str, Any]:
    """Calcula RMSE X, Y, Z, XY y 3D (en metros) comparando camaras alineadas vs GPS UTM."""
    import pycolmap  # type: ignore[import-not-found]

    recon = pycolmap.Reconstruction(str(sparse_geo_dir))
    ref_map = {p["nombre"]: p for p in poses_proyectadas}

    errores: list[tuple[str, float, float, float, float]] = []
    for img in recon.images.values():
        nombre = to_ascii_clean(img.name)
        if nombre not in ref_map:
            continue
        centro = np.asarray(img.projection_center(), dtype=np.float64)
        ref = ref_map[nombre]
        dx = float(centro[0] - ref["x_local"])
        dy = float(centro[1] - ref["y_local"])
        dz = float(centro[2] - ref["z_local"])
        d3 = float(math.sqrt(dx * dx + dy * dy + dz * dz))
        errores.append((nombre, dx, dy, dz, d3))

    if not errores:
        raise RuntimeError("No hay camaras comunes entre sparse_geo y las referencias GPS.")

    arr = np.array([[e[1], e[2], e[3]] for e in errores], dtype=np.float64)
    rmse_x = float(np.sqrt(np.mean(arr[:, 0] ** 2)))
    rmse_y = float(np.sqrt(np.mean(arr[:, 1] ** 2)))
    rmse_z = float(np.sqrt(np.mean(arr[:, 2] ** 2)))
    rmse_xy = float(np.sqrt(np.mean(arr[:, 0] ** 2 + arr[:, 1] ** 2)))
    rmse_3d = float(np.sqrt(np.mean(np.sum(arr ** 2, axis=1))))
    max_3d = float(np.max(np.linalg.norm(arr, axis=1)))

    if residuos_csv_path is not None:
        errores_ord = sorted(errores, key=lambda item: item[0].lower())
        with residuos_csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["imagen", "dx_m", "dy_m", "dz_m", "err_3d_m"])
            for nombre, dx, dy, dz, d3 in errores_ord:
                writer.writerow(
                    [nombre, f"{dx:.4f}", f"{dy:.4f}", f"{dz:.4f}", f"{d3:.4f}"]
                )

    return {
        "camaras_evaluadas": len(errores),
        "rmse_x_m": round(rmse_x, 4),
        "rmse_y_m": round(rmse_y, 4),
        "rmse_z_m": round(rmse_z, 4),
        "rmse_xy_m": round(rmse_xy, 4),
        "rmse_3d_m": round(rmse_3d, 4),
        "error_max_3d_m": round(max_3d, 4),
    }


def exportar_nube_las(
    sparse_geo_dir: Path,
    las_path: Path,
    epsg: int,
    offset_utm: dict[str, float],
) -> dict[str, Any]:
    """Exporta los puntos 3D de sparse_geo a LAS 1.4 en coordenadas UTM absolutas con CRS."""
    import pycolmap  # type: ignore[import-not-found]

    recon = pycolmap.Reconstruction(str(sparse_geo_dir))
    pts = list(recon.points3D.values())
    if not pts:
        raise RuntimeError("La reconstruccion georreferenciada no contiene puntos 3D.")

    coords_local = np.array([p.xyz for p in pts], dtype=np.float64)
    colores = np.array([p.color for p in pts], dtype=np.uint16)

    e0 = float(offset_utm["easting_0"])
    n0 = float(offset_utm["northing_0"])
    z0 = float(offset_utm["altitud_0"])

    xs = coords_local[:, 0] + e0
    ys = coords_local[:, 1] + n0
    zs = coords_local[:, 2] + z0

    header = laspy.LasHeader(point_format=2, version="1.4")
    header.scales = np.array([0.001, 0.001, 0.001], dtype=np.float64)
    header.offsets = np.array([e0, n0, z0], dtype=np.float64)
    header.add_crs(CRS.from_epsg(epsg))

    las = laspy.LasData(header)
    las.x = xs
    las.y = ys
    las.z = zs
    las.red = colores[:, 0] * 257
    las.green = colores[:, 1] * 257
    las.blue = colores[:, 2] * 257

    las.write(str(las_path))

    return {
        "puntos_exportados": len(pts),
        "bbox_utm": {
            "easting_min": round(float(np.min(xs)), 3),
            "easting_max": round(float(np.max(xs)), 3),
            "northing_min": round(float(np.min(ys)), 3),
            "northing_max": round(float(np.max(ys)), 3),
            "z_min_m": round(float(np.min(zs)), 3),
            "z_max_m": round(float(np.max(zs)), 3),
        },
        "dimensiones_m": {
            "ancho_x_m": round(float(np.max(xs) - np.min(xs)), 2),
            "largo_y_m": round(float(np.max(ys) - np.min(ys)), 2),
            "rango_z_m": round(float(np.max(zs) - np.min(zs)), 2),
        },
    }
