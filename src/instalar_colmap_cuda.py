"""Descarga e instala el binario oficial COLMAP CUDA para Windows en bin/colmap."""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

import requests


ROOT_DIR = Path(__file__).resolve().parent.parent
BIN_COLMAP_DIR = ROOT_DIR / "bin" / "colmap"
DEFAULT_VERSION = "4.2.1"
ASSET_NAME = "colmap-x64-windows-cuda.zip"


def resolver_url(version: str) -> str:
    """Construye la URL oficial de descarga en GitHub Releases de colmap/colmap."""
    if version.lower() == "latest":
        resp = requests.get(
            "https://api.github.com/repos/colmap/colmap/releases/latest",
            timeout=20,
        )
        resp.raise_for_status()
        data = resp.json()
        for asset in data.get("assets", []):
            if asset.get("name", "").lower() == ASSET_NAME:
                return str(asset["browser_download_url"])
        raise RuntimeError(f"No se encontro {ASSET_NAME} en la ultima release de COLMAP.")
    return (
        f"https://github.com/colmap/colmap/releases/download/"
        f"{version}/{ASSET_NAME}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Instala COLMAP Windows CUDA en bin/colmap/."
    )
    parser.add_argument(
        "--version",
        default=DEFAULT_VERSION,
        help=f"Version de COLMAP a descargar o 'latest' (defecto: {DEFAULT_VERSION}).",
    )
    parser.add_argument(
        "--forzar",
        action="store_true",
        help="Reinstala aunque bin/colmap/bin/colmap.exe ya exista.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    colmap_exe = BIN_COLMAP_DIR / "bin" / "colmap.exe"

    if colmap_exe.is_file() and not args.forzar:
        print(f"[INFO] COLMAP ya esta instalado en: {colmap_exe}")
        print("[INFO] Use --forzar para reinstalar.")
        return 0

    url = resolver_url(args.version)
    BIN_COLMAP_DIR.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = BIN_COLMAP_DIR.parent / f"_tmp_{ASSET_NAME}"

    print(f"[INFO] Descargando COLMAP CUDA ({args.version}) desde:")
    print(f"       {url}")
    try:
        with requests.get(url, stream=True, timeout=120) as resp:
            resp.raise_for_status()
            total = 0
            with tmp_zip.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=1024 * 512):
                    if chunk:
                        fh.write(chunk)
                        total += len(chunk)
        print(f"[INFO] Descarga completada ({total / (1024 * 1024):.1f} MB).")

        if BIN_COLMAP_DIR.exists():
            shutil.rmtree(BIN_COLMAP_DIR)
        BIN_COLMAP_DIR.mkdir(parents=True, exist_ok=True)

        print(f"[INFO] Extrayendo en {BIN_COLMAP_DIR}...")
        with zipfile.ZipFile(tmp_zip, "r") as zf:
            zf.extractall(BIN_COLMAP_DIR)

        if not colmap_exe.is_file():
            raise RuntimeError(f"No se encontro {colmap_exe} tras la extraccion.")
        print(f"[OK] COLMAP CUDA instalado en: {colmap_exe}")
        return 0
    finally:
        if tmp_zip.exists():
            tmp_zip.unlink()


if __name__ == "__main__":
    raise SystemExit(main())
