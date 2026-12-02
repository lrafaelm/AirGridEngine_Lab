"""Descarga y validacion del micro-dataset publico rapido para AirGrid Engine Lab."""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path
from typing import Any

import requests
from PIL import Image


ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT_DIR / "datasets" / "01_rapido_20fotos"
DATASET_URL = (
    "https://github.com/pierotofy/drone_dataset_brighton_beach/"
    "archive/refs/heads/master.zip"
)
MIN_FOTOS_VALIDAS = 15
JPEG_EXTS = {".jpg", ".jpeg"}
VALID_JPEG_FORMATS = {"JPEG", "MPO"}


def to_ascii(text: str) -> str:
    """Normaliza texto a ASCII puro."""
    return text.encode("ascii", errors="ignore").decode("ascii").strip()


def listar_jpegs(carpeta: Path) -> list[Path]:
    """Devuelve la lista ordenada de archivos JPEG en la carpeta."""
    if not carpeta.exists():
        return []
    archivos = [
        p
        for p in carpeta.iterdir()
        if p.is_file() and p.suffix.lower() in JPEG_EXTS
    ]
    return sorted(archivos, key=lambda p: p.name.lower())


def descargar_brighton_beach(destino: Path) -> int:
    """Descarga el lote publico brighton_beach (18 fotos) si la carpeta esta vacia."""
    destino.mkdir(parents=True, exist_ok=True)
    tmp_zip = destino / "_tmp_brighton_beach.zip"

    print(f"[INFO] Descargando micro-dataset desde: {DATASET_URL}")
    try:
        with requests.get(DATASET_URL, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            total_bytes = 0
            with tmp_zip.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        fh.write(chunk)
                        total_bytes += len(chunk)
        print(f"[INFO] Descarga completada ({total_bytes / (1024 * 1024):.2f} MB).")

        extraidas = 0
        with zipfile.ZipFile(tmp_zip, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                parts = Path(member.filename).parts
                if len(parts) < 2:
                    continue
                ext = Path(member.filename).suffix.lower()
                if ext not in JPEG_EXTS:
                    continue
                if "images" not in [p.lower() for p in parts[:-1]]:
                    continue

                nombre_limpio = to_ascii(Path(member.filename).name)
                if not nombre_limpio:
                    continue
                ruta_salida = destino / nombre_limpio
                with zf.open(member, "r") as src, ruta_salida.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                extraidas += 1

        print(f"[INFO] Imagenes extraidas en {destino}: {extraidas}")
        return extraidas
    finally:
        if tmp_zip.exists():
            tmp_zip.unlink()


def validar_dataset(carpeta: Path) -> dict[str, Any]:
    """Valida integridad JPEG y presencia de metadatos EXIF en todas las fotos."""
    archivos = listar_jpegs(carpeta)
    validas = 0
    invalidas: list[str] = []
    con_exif = 0
    con_gps = 0
    camaras: set[str] = set()
    resoluciones: set[str] = set()

    for ruta in archivos:
        try:
            with Image.open(ruta) as img:
                fmt = img.format
                img.verify()
            if fmt not in VALID_JPEG_FORMATS:
                invalidas.append(f"{ruta.name} (formato={fmt})")
                continue

            with Image.open(ruta) as img:
                w, h = img.size
                resoluciones.add(f"{w}x{h}")
                exif = img.getexif()
                if exif and len(exif) > 0:
                    con_exif += 1
                    make = to_ascii(str(exif.get(271, "")))
                    model = to_ascii(str(exif.get(272, "")))
                    etiqueta = " ".join(x for x in (make, model) if x).strip()
                    if etiqueta:
                        camaras.add(etiqueta)
                    if 34853 in exif:
                        con_gps += 1
            validas += 1
        except Exception as exc:  # noqa: BLE001
            invalidas.append(f"{ruta.name} ({to_ascii(str(exc))})")

    return {
        "total_archivos": len(archivos),
        "validas_jpeg": validas,
        "invalidas": invalidas,
        "con_exif": con_exif,
        "con_gps_exif": con_gps,
        "camaras": sorted(camaras),
        "resoluciones": sorted(resoluciones),
    }


def main() -> int:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    existentes = listar_jpegs(DATASET_DIR)

    if existentes:
        print(
            f"[INFO] La carpeta {DATASET_DIR} ya contiene {len(existentes)} "
            "imagenes JPEG. Se omite la descarga."
        )
    else:
        descargar_brighton_beach(DATASET_DIR)

    resumen = validar_dataset(DATASET_DIR)

    print("============================================================")
    print("  VALIDACION MICRO-DATASET RAPIDO (01_rapido_20fotos)")
    print("============================================================")
    print(f"Carpeta:          {DATASET_DIR}")
    print(f"JPEG encontrados: {resumen['total_archivos']}")
    print(f"JPEG validos:     {resumen['validas_jpeg']}")
    print(f"Con EXIF:         {resumen['con_exif']}")
    print(f"Con GPS EXIF:     {resumen['con_gps_exif']}")
    print(f"Camaras:          {', '.join(resumen['camaras']) or 'N/A'}")
    print(f"Resoluciones:     {', '.join(resumen['resoluciones']) or 'N/A'}")
    if resumen["invalidas"]:
        print(f"Archivos invalidos ({len(resumen['invalidas'])}):")
        for item in resumen["invalidas"]:
            print(f"  - {item}")
    print("============================================================")

    if resumen["invalidas"] or resumen["validas_jpeg"] < MIN_FOTOS_VALIDAS:
        print("[ERROR] El micro-dataset no cumple los criterios minimos de validacion.")
        return 1

    print("[OK] Micro-dataset listo y verificado.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
