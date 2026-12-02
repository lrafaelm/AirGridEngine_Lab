"""Suite de pruebas de humo offline para AirGrid Engine Lab (sin red ni Docker)."""

from __future__ import annotations

import json
import py_compile
import struct
import tempfile
from pathlib import Path

import laspy
import numpy as np
import rasterio

from airgrid_engine import actualizar_etapa, cargar_o_crear_checkpoint
from georef_utils import (
    cargar_gcps_csv,
    convertir_ply_densa_a_las,
    detectar_epsg_utm,
    guardar_json_atomico,
)
from hito4_productos_gis import (
    escribir_geotiff_float32,
    evaluar_gcps_en_dsm,
    generar_dsm_desde_las,
    generar_mdt_desde_dsm,
)


ROOT_DIR = Path(__file__).resolve().parent.parent


def test_sintaxis_y_ascii() -> None:
    archivos = (
        sorted((ROOT_DIR / "src").glob("*.py"))
        + sorted(ROOT_DIR.glob("*.bat"))
        + [
            ROOT_DIR / "README.md",
            ROOT_DIR / "README_LAB.md",
            ROOT_DIR / "ESTADO_PROYECTO.md",
            ROOT_DIR / "requirements.txt",
            ROOT_DIR / ".gitignore",
            ROOT_DIR / ".gitattributes",
        ]
    )
    for ruta in archivos:
        if not ruta.is_file():
            continue
        texto = ruta.read_text(encoding="utf-8")
        texto.encode("ascii")
        if ruta.suffix == ".py":
            py_compile.compile(str(ruta), doraise=True)
    print(f"[PASS] test_sintaxis_y_ascii ({len(archivos)} archivos)")


def test_utm_y_json_atomico() -> None:
    epsg_n, crs_n = detectar_epsg_utm(43.31, -3.01)  # Bilbao / Sestao -> 30N
    assert epsg_n == 32630 and crs_n == "EPSG:32630"
    epsg_s, crs_s = detectar_epsg_utm(-29.758, -71.327)  # Chile -> 19S
    assert epsg_s == 32719 and crs_s == "EPSG:32719"

    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "test.json"
        guardar_json_atomico(p, {"estado": "ok", "valor": 42})
        data = json.loads(p.read_text(encoding="utf-8"))
        assert data["valor"] == 42
        assert not (Path(tmp) / "test.json.tmp").exists()
    print("[PASS] test_utm_y_json_atomico")


def test_ply_a_las_dsm_mdt_y_gcps() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        ply_path = tmp_dir / "sintetica.ply"
        las_path = tmp_dir / "sintetica_utm.las"
        dsm_tif = tmp_dir / "dsm.tif"
        mdt_tif = tmp_dir / "mdt.tif"
        gcp_csv = tmp_dir / "gcps.csv"

        # Crear nube sintetica 20m x 20m con plano base Z=100m y bloque central Z=105m
        xs_g, ys_g = np.meshgrid(
            np.linspace(0.0, 20.0, 41, dtype=np.float32),
            np.linspace(0.0, 20.0, 41, dtype=np.float32),
        )
        xs = xs_g.ravel()
        ys = ys_g.ravel()
        zs = np.full_like(xs, 100.0)
        bloque = (xs >= 8.0) & (xs <= 12.0) & (ys >= 8.0) & (ys <= 12.0)
        zs[bloque] = 105.0

        header = (
            "ply\n"
            "format binary_little_endian 1.0\n"
            f"element vertex {len(xs)}\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
            "end_header\n"
        ).encode("ascii")

        with ply_path.open("wb") as fh:
            fh.write(header)
            for x, y, z in zip(xs, ys, zs):
                fh.write(struct.pack("<fffBBB", float(x), float(y), float(z), 120, 180, 90))

        offset = {"easting_0": 500000.0, "northing_0": 4795000.0, "altitud_0": 0.0}
        stats = convertir_ply_densa_a_las(ply_path, las_path, epsg=32630, offset_utm=offset)
        assert stats["puntos_densos"] == len(xs)
        assert stats["densidad_pts_m2"] > 0

        las = laspy.read(str(las_path))
        assert las.header.parse_crs().to_epsg() == 32630

        dsm, dsm_info = generar_dsm_desde_las(las_path, gsd_m=0.5)
        escribir_geotiff_float32(
            dsm_tif, dsm, dsm_info["x_min"], dsm_info["y_max"], dsm_info["gsd_m"], 32630
        )
        with rasterio.open(str(dsm_tif)) as src:
            assert src.crs.to_epsg() == 32630

        mdt, mdt_info = generar_mdt_desde_dsm(dsm, gsd_m=0.5, radio_apertura_m=3.0)
        escribir_geotiff_float32(
            mdt_tif, mdt, dsm_info["x_min"], dsm_info["y_max"], dsm_info["gsd_m"], 32630
        )
        assert mdt_info["z_max_m"] < dsm_info["z_max_m"]

        gcp_csv.write_text(
            "id,x,y,z\nGCP1,500002.0,4795002.0,100.0\nGCP2,500018.0,4795018.0,100.0\n",
            encoding="utf-8",
        )
        gcps = cargar_gcps_csv(gcp_csv, epsg_destino=32630)
        ev = evaluar_gcps_en_dsm(gcps, dsm, dsm_info)
        assert ev["gcps_evaluados"] == 2
        assert ev["rmse_z_m"] == 0.0
    print("[PASS] test_ply_a_las_dsm_mdt_y_gcps")


def test_checkpoint_y_reanudacion() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp) / "run_test"
        ckpt = cargar_o_crear_checkpoint(
            run_dir=run_dir,
            entrada=tmp,
            perfil="rapido",
            gcps=None,
            epsg=32630,
            forzar_cpu=False,
            limpiar_intermedios=False,
            reanudar=False,
        )
        actualizar_etapa(run_dir, ckpt, "diagnostico", "done", tiempo_seg=1.2)
        ckpt2 = cargar_o_crear_checkpoint(
            run_dir=run_dir,
            entrada=None,
            perfil="estandar",
            gcps=None,
            epsg=None,
            forzar_cpu=False,
            limpiar_intermedios=False,
            reanudar=True,
        )
        assert ckpt2["etapas"]["diagnostico"]["estado"] == "done"
        assert ckpt2["etapas"]["sfm_geo"]["estado"] == "pending"
    print("[PASS] test_checkpoint_y_reanudacion")


def main() -> int:
    test_sintaxis_y_ascii()
    test_utm_y_json_atomico()
    test_ply_a_las_dsm_mdt_y_gcps()
    test_checkpoint_y_reanudacion()
    print("============================================================")
    print("  [OK] TODAS LAS PRUEBAS DE HUMO SUPERADAS")
    print("============================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
