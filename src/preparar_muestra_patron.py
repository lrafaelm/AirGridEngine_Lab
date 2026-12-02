"""Seleccion segura en modo solo lectura e inspeccion EXIF/XMP para Hito 1B."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image
from PIL.ExifTags import IFD


ROOT_DIR = Path(__file__).resolve().parent.parent
DESTINO_DIR = ROOT_DIR / "datasets" / "03_patron_referencia"
MANIFIESTO_PATH = DESTINO_DIR / "manifiesto_muestra.json"
JPEG_EXTS = {".jpg", ".jpeg"}
VALID_JPEG_FORMATS = {"JPEG", "MPO"}
MIN_CANTIDAD = 30
MAX_CANTIDAD = 50

RTK_FLAG_MAP = {
    "0": "0_NO_POS",
    "16": "16_GPS_SINGLE",
    "34": "34_RTK_FLOAT",
    "50": "50_RTK_FIXED",
}


def to_ascii_clean(value: Any) -> str:
    """Convierte a ASCII puro eliminando nulos y colapsando espacios."""
    if value is None:
        return ""
    text = str(value).replace("\x00", " ")
    ascii_only = text.encode("ascii", errors="ignore").decode("ascii")
    return " ".join(ascii_only.split())


def parse_float(value: Any) -> float | None:
    """Convierte IFDRational, tupla racional o texto numerico a float."""
    if value is None:
        return None
    try:
        if isinstance(value, tuple) and len(value) == 2 and value[1] != 0:
            return round(float(value[0]) / float(value[1]), 4)
        return round(float(value), 4)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def listar_jpegs(carpeta: Path) -> list[Path]:
    """Devuelve lista ordenada alfabeticamente de archivos .jpg/.jpeg."""
    if not carpeta.is_dir():
        return []
    return sorted(
        [
            p
            for p in carpeta.iterdir()
            if p.is_file() and p.suffix.lower() in JPEG_EXTS
        ],
        key=lambda p: p.name.lower(),
    )


def extraer_xmp_dict(ruta: Path) -> dict[str, str]:
    """Lee el bloque XMP embebido en los primeros 128 KB del JPEG (solo lectura)."""
    datos: dict[str, str] = {}
    try:
        with ruta.open("rb") as fh:
            cabecera = fh.read(131072)
        i0 = cabecera.find(b"<x:xmpmeta")
        i1 = cabecera.find(b"</x:xmpmeta>")
        if i0 == -1 or i1 == -1 or i1 <= i0:
            return datos
        xmp_text = cabecera[i0 : i1 + 12].decode("utf-8", errors="ignore")
        for attr, val in re.findall(r'([\w:-]+)="([^"]*)"', xmp_text):
            datos[to_ascii_clean(attr)] = to_ascii_clean(val)
    except Exception:  # noqa: BLE001
        return datos
    return datos


def inspeccionar_imagen(ruta: Path) -> dict[str, Any]:
    """Extrae metadatos tecnicos EXIF y XMP de una imagen JPEG (solo lectura)."""
    with Image.open(ruta) as img:
        fmt = img.format
        img.verify()
    if fmt not in VALID_JPEG_FORMATS:
        raise ValueError(f"Formato no soportado: {fmt}")

    xmp = extraer_xmp_dict(ruta)

    with Image.open(ruta) as img:
        w, h = img.size
        exif = img.getexif()
        make = to_ascii_clean(exif.get(271)) or xmp.get("tiff:Make", "")
        model = to_ascii_clean(exif.get(272)) or xmp.get("tiff:Model", "")

        exif_ifd = exif.get_ifd(IFD.Exif) if exif else {}
        gps_ifd = exif.get_ifd(IFD.GPSInfo) if exif else {}

        focal_mm = parse_float(exif_ifd.get(37386))
        focal_35_raw = parse_float(exif_ifd.get(41989))
        focal_35mm = int(round(focal_35_raw)) if focal_35_raw is not None else None
        gps_exif = bool(gps_ifd and (2 in gps_ifd and 4 in gps_ifd))

    rtk_flag = xmp.get("drone-dji:RtkFlag")
    rtk_presente = rtk_flag is not None or any(
        k.startswith("drone-dji:Rtk") for k in xmp
    )
    gps_xmp = bool(
        xmp.get("drone-dji:GpsLatitude")
        and (xmp.get("drone-dji:GpsLongtitude") or xmp.get("drone-dji:GpsLongitude"))
    )

    return {
        "archivo": to_ascii_clean(ruta.name),
        "fabricante": make or "DESCONOCIDO",
        "modelo": model or "DESCONOCIDO",
        "focal_mm": focal_mm,
        "focal_35mm": focal_35mm,
        "resolucion_px": f"{w}x{h}",
        "gps_en_exif": gps_exif,
        "gps_en_xmp": gps_xmp,
        "rtk_en_xmp": rtk_presente,
        "rtk_flag": rtk_flag,
        "dewarp_flag": xmp.get("drone-dji:DewarpFlag"),
        "altitud_relativa_m": parse_float(xmp.get("drone-dji:RelativeAltitude")),
    }


def copiar_bloque_central(
    origen: Path,
    destino: Path,
    cantidad: int,
    sobrescribir: bool,
) -> dict[str, Any]:
    """Copia en modo solo lectura un bloque central consecutivo hacia destino."""
    destino.mkdir(parents=True, exist_ok=True)
    existentes = listar_jpegs(destino)

    if existentes and not sobrescribir:
        print(
            f"[INFO] La carpeta {destino} ya contiene {len(existentes)} fotos. "
            "Se omite la copia (use --sobrescribir para reemplazar)."
        )
        return {
            "copia_realizada": False,
            "total_en_origen": len(listar_jpegs(origen)) if origen.is_dir() else None,
            "indice_inicio": None,
            "indice_fin": None,
            "fotos_en_destino": existentes,
        }

    if not origen.is_dir():
        raise FileNotFoundError(f"La carpeta origen no existe: {origen}")

    fotos_origen = listar_jpegs(origen)
    total_origen = len(fotos_origen)
    if total_origen < cantidad:
        raise ValueError(
            f"El origen solo contiene {total_origen} fotos, menor que --cantidad {cantidad}."
        )

    if existentes and sobrescribir:
        print(
            f"[INFO] Limpiando {len(existentes)} fotos previas en {destino} "
            "por --sobrescribir..."
        )
        for prev in existentes:
            prev.unlink()
        if MANIFIESTO_PATH.exists():
            MANIFIESTO_PATH.unlink()

    inicio = (total_origen - cantidad) // 2
    fin = inicio + cantidad
    seleccion = fotos_origen[inicio:fin]

    print(
        f"[INFO] Copiando en modo solo lectura {len(seleccion)} fotos centrales "
        f"(indices {inicio}..{fin - 1} de {total_origen}) hacia {destino}..."
    )
    copiadas: list[Path] = []
    for src in seleccion:
        nombre_dst = to_ascii_clean(src.name)
        dst = destino / nombre_dst
        shutil.copy2(src, dst)
        copiadas.append(dst)

    return {
        "copia_realizada": True,
        "total_en_origen": total_origen,
        "indice_inicio": inicio,
        "indice_fin": fin - 1,
        "fotos_en_destino": sorted(copiadas, key=lambda p: p.name.lower()),
    }


def construir_manifiesto(
    origen: Path,
    info_copia: dict[str, Any],
) -> dict[str, Any]:
    """Inspecciona todas las fotos en destino y construye manifiesto_muestra.json."""
    fotos: list[Path] = info_copia["fotos_en_destino"]
    if not fotos:
        raise RuntimeError(f"No hay fotos JPEG en {DESTINO_DIR} para inspeccionar.")

    registros: list[dict[str, Any]] = []
    for ruta in fotos:
        registros.append(inspeccionar_imagen(ruta))

    fabricantes = sorted({r["fabricante"] for r in registros})
    modelos = sorted({r["modelo"] for r in registros})
    focales = sorted({r["focal_mm"] for r in registros if r["focal_mm"] is not None})
    focales_35 = sorted(
        {r["focal_35mm"] for r in registros if r["focal_35mm"] is not None}
    )
    resoluciones = sorted({r["resolucion_px"] for r in registros})

    firmas_camara = {
        (r["fabricante"], r["modelo"], r["focal_mm"], r["resolucion_px"])
        for r in registros
    }
    consistencia_camara = len(firmas_camara) == 1

    fotos_con_gps_exif = sum(1 for r in registros if r["gps_en_exif"])
    fotos_con_gps_xmp = sum(1 for r in registros if r["gps_en_xmp"])
    fotos_con_rtk_xmp = sum(1 for r in registros if r["rtk_en_xmp"])

    conteo_rtk_flags: dict[str, int] = {}
    for r in registros:
        flag = r["rtk_flag"]
        if flag is not None:
            etiqueta = RTK_FLAG_MAP.get(flag, f"FLAG_{flag}")
            conteo_rtk_flags[etiqueta] = conteo_rtk_flags.get(etiqueta, 0) + 1

    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "origen": to_ascii_clean(str(origen)),
        "destino": to_ascii_clean(str(DESTINO_DIR)),
        "copia_realizada": bool(info_copia["copia_realizada"]),
        "total_en_origen": info_copia["total_en_origen"],
        "cantidad_muestra": len(registros),
        "indice_inicio": info_copia["indice_inicio"],
        "indice_fin": info_copia["indice_fin"],
        "primera_foto": registros[0]["archivo"],
        "ultima_foto": registros[-1]["archivo"],
        "fabricante": fabricantes[0] if len(fabricantes) == 1 else ", ".join(fabricantes),
        "modelo": modelos[0] if len(modelos) == 1 else ", ".join(modelos),
        "focal_mm": focales[0] if len(focales) == 1 else None,
        "focal_35mm": focales_35[0] if len(focales_35) == 1 else None,
        "resolucion_px": (
            resoluciones[0] if len(resoluciones) == 1 else ", ".join(resoluciones)
        ),
        "gps_en_exif": fotos_con_gps_exif == len(registros),
        "fotos_con_gps_exif": fotos_con_gps_exif,
        "gps_en_xmp": fotos_con_gps_xmp > 0,
        "rtk_en_xmp": fotos_con_rtk_xmp > 0,
        "fotos_con_rtk_xmp": fotos_con_rtk_xmp,
        "rtk_flags_detectados": conteo_rtk_flags,
        "consistencia_camara": consistencia_camara,
        "valores_unicos": {
            "fabricantes": fabricantes,
            "modelos": modelos,
            "focales_mm": focales,
            "focales_35mm": focales_35,
            "resoluciones_px": resoluciones,
        },
        "archivos": [r["archivo"] for r in registros],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Copia en modo solo lectura un bloque central de fotos hacia "
            "datasets/03_patron_referencia y genera manifiesto_muestra.json."
        )
    )
    parser.add_argument(
        "--origen",
        required=True,
        help="Ruta de la carpeta origen con las fotos brutas (solo lectura).",
    )
    parser.add_argument(
        "--cantidad",
        type=int,
        default=40,
        help=f"Cantidad de fotos consecutivas a copiar (rango {MIN_CANTIDAD}-{MAX_CANTIDAD}, defecto 40).",
    )
    parser.add_argument(
        "--sobrescribir",
        action="store_true",
        help="Sobrescribe la muestra previa en datasets/03_patron_referencia.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.cantidad < MIN_CANTIDAD or args.cantidad > MAX_CANTIDAD:
        print(
            f"[ERROR] --cantidad debe estar entre {MIN_CANTIDAD} y {MAX_CANTIDAD} "
            f"(recibido: {args.cantidad})."
        )
        return 1

    origen = Path(args.origen).resolve()
    info_copia = copiar_bloque_central(
        origen=origen,
        destino=DESTINO_DIR,
        cantidad=args.cantidad,
        sobrescribir=args.sobrescribir,
    )
    manifiesto = construir_manifiesto(origen=origen, info_copia=info_copia)

    with MANIFIESTO_PATH.open("w", encoding="utf-8") as fh:
        json.dump(manifiesto, fh, indent=2, ensure_ascii=True)
        fh.write("\n")

    print("============================================================")
    print("  MANIFIESTO DE MUESTRA PATRON (03_patron_referencia)")
    print("============================================================")
    print(f"Origen (solo lectura): {manifiesto['origen']}")
    print(f"Destino:               {manifiesto['destino']}")
    print(
        f"Bloque seleccionado:   {manifiesto['cantidad_muestra']} fotos "
        f"({manifiesto['primera_foto']} .. {manifiesto['ultima_foto']})"
    )
    print(f"Fabricante (Make):     {manifiesto['fabricante']}")
    print(f"Modelo (Model):        {manifiesto['modelo']}")
    print(
        f"Focal real / 35 mm:    {manifiesto['focal_mm']} mm / "
        f"{manifiesto['focal_35mm']} mm"
    )
    print(f"Resolucion px:         {manifiesto['resolucion_px']}")
    print(
        f"GPS en EXIF:           {manifiesto['gps_en_exif']} "
        f"({manifiesto['fotos_con_gps_exif']}/{manifiesto['cantidad_muestra']})"
    )
    print(
        f"RTK en XMP:            {manifiesto['rtk_en_xmp']} "
        f"({manifiesto['rtk_flags_detectados']})"
    )
    print(f"Consistencia camara:   {manifiesto['consistencia_camara']}")
    print(f"Manifiesto guardado:   {MANIFIESTO_PATH}")
    print("============================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
