"""Utilidades de georreferenciacion metrica (EXIF/XMP -> UTM, RMSE y LAS 1.4)."""

from __future__ import annotations

import csv
import json
import math
import os
import re
import sqlite3
import struct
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


_PLY_TYPE_MAP = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "i2",
    "int16": "i2",
    "ushort": "u2",
    "uint16": "u2",
    "int": "i4",
    "int32": "i4",
    "uint": "u4",
    "uint32": "u4",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
}


def leer_ply_binario_rapido(ply_path: Path) -> np.ndarray:
    """Lee un archivo PLY binary_little_endian en un structured array de NumPy."""
    with ply_path.open("rb") as fh:
        formato = None
        num_vertices = 0
        en_vertex = False
        campos: list[tuple[str, str]] = []

        while True:
            raw_line = fh.readline()
            if not raw_line:
                raise ValueError("Cabecera PLY incompleta (sin end_header).")
            line = raw_line.decode("ascii", errors="strict").strip()
            if line == "end_header":
                break
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "format":
                formato = parts[1]
            elif parts[0] == "element":
                en_vertex = parts[1] == "vertex"
                if en_vertex:
                    num_vertices = int(parts[2])
            elif parts[0] == "property" and en_vertex:
                if parts[1] == "list":
                    raise ValueError("Propiedades list no soportadas en vertex PLY.")
                np_code = _PLY_TYPE_MAP.get(parts[1])
                if np_code is None:
                    raise ValueError(f"Tipo PLY no soportado: {parts[1]}")
                campos.append((parts[2], "<" + np_code))

        if formato != "binary_little_endian":
            raise ValueError(f"Formato PLY no soportado para lectura rapida: {formato}")
        if num_vertices <= 0:
            raise ValueError("El archivo PLY no contiene vertices.")

        dtype = np.dtype(campos)
        data = np.fromfile(fh, dtype=dtype, count=num_vertices)
        if len(data) != num_vertices:
            raise ValueError(
                f"Lectura PLY incompleta: esperados {num_vertices}, leidos {len(data)}."
            )
        return data


def convertir_ply_densa_a_las(
    ply_path: Path,
    las_path: Path,
    epsg: int,
    offset_utm: dict[str, float],
) -> dict[str, Any]:
    """Convierte una nube densa PLY (local UTM) a LAS 1.4 UTM absoluto con CRS y calcula densidad."""
    verts = leer_ply_binario_rapido(ply_path)
    n_pts = int(len(verts))
    if n_pts == 0:
        raise RuntimeError("La nube densa PLY tiene 0 puntos.")

    e0 = float(offset_utm["easting_0"])
    n0 = float(offset_utm["northing_0"])
    z0 = float(offset_utm["altitud_0"])

    xs = verts["x"].astype(np.float64) + e0
    ys = verts["y"].astype(np.float64) + n0
    zs = verts["z"].astype(np.float64) + z0

    header = laspy.LasHeader(point_format=2, version="1.4")
    header.scales = np.array([0.001, 0.001, 0.001], dtype=np.float64)
    header.offsets = np.array([e0, n0, z0], dtype=np.float64)
    header.add_crs(CRS.from_epsg(epsg))

    las = laspy.LasData(header)
    las.x = xs
    las.y = ys
    las.z = zs

    names = set(verts.dtype.names or ())
    if {"red", "green", "blue"}.issubset(names):
        las.red = verts["red"].astype(np.uint16) * 257
        las.green = verts["green"].astype(np.uint16) * 257
        las.blue = verts["blue"].astype(np.uint16) * 257

    las.write(str(las_path))

    # Estimacion real de superficie cubierta (malla de celdas 1 m x 1 m ocupadas)
    cx = np.floor(xs - e0).astype(np.int64)
    cy = np.floor(ys - n0).astype(np.int64)
    celdas_packed = (cx << 32) ^ (cy & 0xFFFFFFFF)
    superficie_m2 = float(len(np.unique(celdas_packed)))
    densidad_pts_m2 = round(n_pts / superficie_m2, 2) if superficie_m2 > 0 else 0.0

    x_min, x_max = float(np.min(xs)), float(np.max(xs))
    y_min, y_max = float(np.min(ys)), float(np.max(ys))
    z_min, z_max = float(np.min(zs)), float(np.max(zs))

    return {
        "puntos_densos": n_pts,
        "superficie_cubierta_m2": round(superficie_m2, 2),
        "densidad_pts_m2": densidad_pts_m2,
        "bbox_utm": {
            "easting_min": round(x_min, 3),
            "easting_max": round(x_max, 3),
            "northing_min": round(y_min, 3),
            "northing_max": round(y_max, 3),
            "z_min_m": round(z_min, 3),
            "z_max_m": round(z_max, 3),
        },
        "dimensiones_m": {
            "ancho_x_m": round(x_max - x_min, 2),
            "largo_y_m": round(y_max - y_min, 2),
            "rango_z_m": round(z_max - z_min, 2),
        },
    }


def guardar_json_atomico(ruta: Path, data: dict[str, Any]) -> None:
    """Guarda JSON en ASCII puro de forma atomica (.tmp + os.replace) ante cortes de luz."""
    ruta.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ruta.with_suffix(ruta.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=True)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, ruta)


def cargar_gcps_csv(csv_path: Path, epsg_destino: int) -> list[dict[str, Any]]:
    """Carga puntos de control (GCPs) desde CSV o formato ODM gcp_file.txt/gcp_list.txt."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Archivo GCP no encontrado: {csv_path}")

    lineas = [
        ln.strip()
        for ln in csv_path.read_text(encoding="utf-8", errors="replace").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    if not lineas:
        raise ValueError(f"El archivo GCP esta vacio: {csv_path}")

    # Deteccion automatica de formato ODM gcp_list.txt / gcp_file.txt
    primera = lineas[0]
    if (
        primera.startswith("+proj=")
        or primera.upper().startswith("EPSG:")
        or primera.upper().startswith("WGS84")
    ):
        src_crs = CRS.from_epsg(4326) if primera.upper().startswith("WGS84") else CRS.from_user_input(primera)
        dst_crs = CRS.from_epsg(epsg_destino)
        transformer = Transformer.from_crs(src_crs, dst_crs, always_xy=True)
        unicos: dict[tuple[float, float, float], dict[str, Any]] = {}
        for ln in lineas[1:]:
            parts = ln.split()
            if len(parts) < 3:
                continue
            x_raw = _parse_float(parts[0])
            y_raw = _parse_float(parts[1])
            z_raw = _parse_float(parts[2])
            if x_raw is None or y_raw is None or z_raw is None:
                continue
            clave = (round(x_raw, 3), round(y_raw, 3), round(z_raw, 3))
            if clave not in unicos:
                easting, northing = transformer.transform(float(x_raw), float(y_raw))
                gcp_label = to_ascii_clean(parts[6]) if len(parts) >= 7 else f"GCP_{len(unicos) + 1}"
                unicos[clave] = {
                    "id": gcp_label,
                    "easting": float(easting),
                    "northing": float(northing),
                    "z_m": float(z_raw),
                    "observaciones": 1,
                }
            else:
                unicos[clave]["observaciones"] += 1
        gcps_odm = list(unicos.values())
        if not gcps_odm:
            raise ValueError(f"No se encontraron GCPs validos en formato ODM: {csv_path}")
        return gcps_odm

    gcps: list[dict[str, Any]] = []
    transformer = Transformer.from_crs(
        "EPSG:4326", f"EPSG:{epsg_destino}", always_xy=True
    )

    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError("El archivo CSV de GCPs no tiene cabecera.")
        cols = {c.strip().lower(): c for c in reader.fieldnames if c}

        id_col = cols.get("id") or cols.get("nombre") or cols.get("gcp")
        x_col = cols.get("x") or cols.get("easting") or cols.get("este")
        y_col = cols.get("y") or cols.get("northing") or cols.get("norte")
        lat_col = cols.get("lat") or cols.get("latitude") or cols.get("latitud")
        lon_col = cols.get("lon") or cols.get("lng") or cols.get("longitude") or cols.get("longitud")
        z_col = cols.get("z") or cols.get("alt") or cols.get("altura") or cols.get("elev") or cols.get("cota")

        if z_col is None or ((x_col is None or y_col is None) and (lat_col is None or lon_col is None)):
            raise ValueError(
                "Cabecera GCP invalida. Use columnas (id,x,y,z) o (id,lat,lon,alt)."
            )

        for idx, row in enumerate(reader, start=1):
            gcp_id = to_ascii_clean(row.get(id_col, f"GCP_{idx}")) if id_col else f"GCP_{idx}"
            z_val = _parse_float(row.get(z_col))
            if z_val is None:
                continue
            if x_col and y_col and row.get(x_col) and row.get(y_col):
                e_val = _parse_float(row.get(x_col))
                n_val = _parse_float(row.get(y_col))
                if e_val is None or n_val is None:
                    continue
                easting, northing = float(e_val), float(n_val)
            else:
                lat_val = _parse_float(row.get(lat_col))
                lon_val = _parse_float(row.get(lon_col))
                if lat_val is None or lon_val is None:
                    continue
                easting, northing = transformer.transform(float(lon_val), float(lat_val))

            gcps.append(
                {
                    "id": gcp_id,
                    "easting": float(easting),
                    "northing": float(northing),
                    "z_m": float(z_val),
                }
            )

    if not gcps:
        raise ValueError(f"No se pudieron leer GCPs validos desde: {csv_path}")
    return gcps


def extraer_parametros_camara_xmp(carpeta: Path) -> dict[str, Any] | None:
    """Lee focal y centro optico calibrados desde XMP (si existen) para inicializar OPENCV."""
    imagenes = sorted(
        [
            p
            for p in carpeta.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        ],
        key=lambda p: p.name.lower(),
    )
    if not imagenes:
        return None
    primera = imagenes[0]
    try:
        with primera.open("rb") as fh:
            cabecera = fh.read(131072)
        i0 = cabecera.find(b"<x:xmpmeta")
        i1 = cabecera.find(b"</x:xmpmeta>")
        if i0 == -1 or i1 == -1 or i1 <= i0:
            return None
        xmp_text = cabecera[i0 : i1 + 12].decode("utf-8", errors="ignore")
        attrs = dict(re.findall(r'([\w:-]+)="([^"]*)"', xmp_text))
        f_cal = _parse_float(attrs.get("drone-dji:CalibratedFocalLength"))
        cx_cal = _parse_float(attrs.get("drone-dji:CalibratedOpticalCenterX"))
        cy_cal = _parse_float(attrs.get("drone-dji:CalibratedOpticalCenterY"))
        rtk_flag = to_ascii_clean(attrs.get("drone-dji:RtkFlag", ""))
        if f_cal is None or cx_cal is None or cy_cal is None:
            return None
        return {
            "fx": round(float(f_cal), 4),
            "fy": round(float(f_cal), 4),
            "cx": round(float(cx_cal), 4),
            "cy": round(float(cy_cal), 4),
            "rtk_flag": rtk_flag or None,
        }
    except Exception:  # noqa: BLE001
        return None


def inyectar_priors_cartesianos_db(
    db_path: Path,
    poses_proyectadas: list[dict[str, Any]],
    std_xy_m: float = 0.2,
    std_z_m: float = 0.2,
) -> int:
    """Actualiza la tabla pose_priors de COLMAP con coordenadas cartesianas UTM locales."""
    import pycolmap  # type: ignore[import-not-found]

    ref_map = {p["nombre"]: p for p in poses_proyectadas}
    cs_cartesian = int(pycolmap.PosePriorCoordinateSystem.CARTESIAN)
    var_xy = float(std_xy_m) ** 2
    var_z = float(std_z_m) ** 2
    cov_blob = struct.pack(
        "<9d",
        var_xy, 0.0, 0.0,
        0.0, var_xy, 0.0,
        0.0, 0.0, var_z,
    )

    con = sqlite3.connect(str(db_path))
    actualizadas = 0
    try:
        rows = con.execute("SELECT image_id, name FROM images").fetchall()
        for img_id, name in rows:
            nombre_limpio = to_ascii_clean(name)
            pose = ref_map.get(nombre_limpio)
            if pose is None:
                continue
            pos_blob = struct.pack(
                "<3d",
                float(pose["x_local"]),
                float(pose["y_local"]),
                float(pose["z_local"]),
            )
            cur = con.execute(
                "UPDATE pose_priors SET position=?, position_covariance=?, coordinate_system=? "
                "WHERE corr_data_id=?",
                (pos_blob, cov_blob, cs_cartesian, int(img_id)),
            )
            if cur.rowcount > 0:
                actualizadas += 1
        con.commit()
    finally:
        con.close()
    return actualizadas
