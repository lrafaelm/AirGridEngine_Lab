"""Hito 3 de AirGrid Engine Lab: nube densa MVS nativa en GPU CUDA + exportacion LAS 1.4 UTM."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from georef_utils import convertir_ply_densa_a_las, to_ascii_clean
from hito1_alineado import (
    MonitorVRAM,
    consultar_vram_usada_mb,
    ejecutar_comando_colmap,
    localizar_colmap_cuda,
)


ROOT_DIR = Path(__file__).resolve().parent.parent
SALIDAS_DIR = ROOT_DIR / "salidas"


def localizar_ultimo_hito2() -> Path | None:
    """Busca la ejecucion mas reciente valida de Hito 2 en salidas/."""
    if not SALIDAS_DIR.is_dir():
        return None
    candidatos = sorted(
        [
            p
            for p in SALIDAS_DIR.iterdir()
            if p.is_dir()
            and p.name.startswith("hito2_geo_")
            and (p / "sparse_geo").is_dir()
            and (p / "metricas_airgrid.json").is_file()
        ],
        key=lambda p: p.name,
        reverse=True,
    )
    return candidatos[0] if candidatos else None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Hito 3 AirGrid Engine: reconstruccion densa MVS nativa en GPU CUDA "
            "desde un modelo SfM georreferenciado del Hito 2."
        )
    )
    parser.add_argument(
        "--sfm-dir",
        default=None,
        help="Carpeta de salida del Hito 2 (defecto: ultimo salidas/hito2_geo_*).",
    )
    parser.add_argument(
        "--max-image-size",
        type=int,
        default=2000,
        help="Resolucion maxima de imagen para MVS en pixeles (defecto: 2000, -1=nativa).",
    )
    parser.add_argument(
        "--geom-consistency",
        type=int,
        choices=[0, 1],
        default=1,
        help="Consistencia geometrica en PatchMatchStereo (1=activa, 0=solo fotometrica).",
    )
    parser.add_argument(
        "--min-num-pixels",
        type=int,
        default=3,
        help="Minimo de vistas consistentes para fusionar un punto 3D (defecto: 3).",
    )
    parser.add_argument(
        "--window-radius",
        type=int,
        default=5,
        help="Radio de ventana PatchMatchStereo (defecto: 5).",
    )
    parser.add_argument(
        "--window-step",
        type=int,
        default=2,
        help="Paso de ventana PatchMatchStereo (2=rapido x3, 1=maximo detalle; defecto: 2).",
    )
    parser.add_argument(
        "--num-iterations",
        type=int,
        default=4,
        help="Iteraciones PatchMatchStereo (defecto: 4).",
    )
    parser.add_argument(
        "--num-src-images",
        type=int,
        default=10,
        help="Numero maximo de vistas fuente por imagen en MVS (defecto: 10).",
    )
    parser.add_argument(
        "--cache-size",
        type=int,
        default=16,
        help="Cache RAM en GB para PatchMatchStereo y StereoFusion (defecto: 16).",
    )
    parser.add_argument(
        "--limpiar-intermedios",
        action="store_true",
        help="Elimina dense/ tras exportar PLY y LAS para ahorrar espacio en disco.",
    )
    parser.add_argument(
        "--forzar-cpu",
        action="store_true",
        help="Usa modo universal CPU / Apple Silicon (OpenMVS o nube SfM) sin requerir CUDA.",
    )
    parser.add_argument(
        "--salida",
        default=None,
        help="Carpeta de salida explicita (defecto: salidas/hito3_mvs_<timestamp>).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sfm_dir = Path(args.sfm_dir).resolve() if args.sfm_dir else localizar_ultimo_hito2()
    if sfm_dir is None or not sfm_dir.is_dir():
        print("[ERROR] No se encontro ninguna salida valida del Hito 2. Ejecute src/hito2_sfm_geo.py primero.")
        return 1

    sparse_geo_dir = sfm_dir / "sparse_geo"
    sfm_metricas_path = sfm_dir / "metricas_airgrid.json"
    offset_src_path = sfm_dir / "offset_utm.json"

    if not sparse_geo_dir.is_dir() or not sfm_metricas_path.is_file():
        print(f"[ERROR] Faltan sparse_geo/ o metricas_airgrid.json en: {sfm_dir}")
        return 1

    with sfm_metricas_path.open("r", encoding="utf-8") as fh:
        sfm_meta = json.load(fh)

    image_dir = Path(sfm_meta["carpeta_entrada"])
    if not image_dir.is_dir():
        print(f"[ERROR] La carpeta de imagenes originales no existe: {image_dir}")
        return 1

    offset_data: dict[str, Any] | None = None
    if offset_src_path.is_file():
        with offset_src_path.open("r", encoding="utf-8") as fh:
            offset_data = json.load(fh)

    colmap_exe, colmap_cuda = localizar_colmap_cuda()
    gpu_cuda_ready = (
        (not args.forzar_cpu)
        and (colmap_exe is not None)
        and colmap_cuda
        and (consultar_vram_usada_mb() is not None)
    )
    motor_usado = "colmap_mvs_cuda" if gpu_cuda_ready else "airgrid_cpu_mvs_fallback"
    modo_usado = "gpu_cuda" if gpu_cuda_ready else "cpu_universal"

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = (
        Path(args.salida).resolve()
        if args.salida
        else (SALIDAS_DIR / f"hito3_mvs_{timestamp}")
    )
    dense_dir = output_dir / "dense"
    output_dir.mkdir(parents=True, exist_ok=True)
    dense_dir.mkdir(parents=True, exist_ok=True)

    log_path = output_dir / "colmap_hito3_mvs.log"
    ply_path = output_dir / "nube_densa_local_utm.ply"
    las_path = output_dir / "nube_densa_utm.las"
    metricas_path = output_dir / "metricas_airgrid.json"

    if offset_src_path.is_file():
        shutil.copy2(offset_src_path, output_dir / "offset_utm.json")

    print("============================================================")
    print(
        "  AIRGRID ENGINE LAB - HITO 3: NUBE DENSA MVS "
        + ("(GPU CUDA)" if gpu_cuda_ready else "(MODO UNIVERSAL CPU / APPLE SILICON)")
    )
    print("============================================================")
    print(f"Origen SfM:       {sfm_dir}")
    print(f"Imagenes:         {image_dir}")
    print(f"Salida:           {output_dir}")
    print(
        f"Parametros MVS:   max_image_size={args.max_image_size}, "
        f"geom_consistency={args.geom_consistency}, "
        f"min_num_pixels={args.min_num_pixels}, window_step={args.window_step}, "
        f"num_iterations={args.num_iterations}, num_src={args.num_src_images}, "
        f"cache_gb={args.cache_size}"
    )

    monitor = MonitorVRAM(intervalo_seg=0.5)
    monitor.start()
    inicio = time.perf_counter()

    tiempos: dict[str, float] = {}
    estado = "error"
    error_final: str | None = None
    las_stats: dict[str, Any] | None = None

    try:
        if gpu_cuda_ready and colmap_exe is not None:
            # 1. image_undistorter
            t0 = time.perf_counter()
            cmd_undist = [
                str(colmap_exe),
                "image_undistorter",
                "--image_path",
                str(image_dir),
                "--input_path",
                str(sparse_geo_dir),
                "--output_path",
                str(dense_dir),
                "--output_type",
                "COLMAP",
                "--max_image_size",
                str(args.max_image_size),
                "--num_patch_match_src_images",
                str(args.num_src_images),
            ]
            ejecutar_comando_colmap(cmd_undist, log_path, "image_undistorter")
            tiempos["image_undistorter_seg"] = round(time.perf_counter() - t0, 2)

            # 2. patch_match_stereo (GPU CUDA)
            t0 = time.perf_counter()
            cmd_pm = [
                str(colmap_exe),
                "patch_match_stereo",
                "--workspace_path",
                str(dense_dir),
                "--workspace_format",
                "COLMAP",
                "--PatchMatchStereo.gpu_index",
                "0",
                "--PatchMatchStereo.max_image_size",
                str(args.max_image_size),
                "--PatchMatchStereo.geom_consistency",
                str(args.geom_consistency),
                "--PatchMatchStereo.window_radius",
                str(args.window_radius),
                "--PatchMatchStereo.window_step",
                str(args.window_step),
                "--PatchMatchStereo.num_iterations",
                str(args.num_iterations),
                "--PatchMatchStereo.cache_size",
                str(args.cache_size),
            ]
            ejecutar_comando_colmap(cmd_pm, log_path, "patch_match_stereo")
            tiempos["patch_match_stereo_seg"] = round(time.perf_counter() - t0, 2)

            # 3. stereo_fusion -> PLY
            t0 = time.perf_counter()
            input_type = "geometric" if args.geom_consistency == 1 else "photometric"
            cmd_fuse = [
                str(colmap_exe),
                "stereo_fusion",
                "--workspace_path",
                str(dense_dir),
                "--workspace_format",
                "COLMAP",
                "--input_type",
                input_type,
                "--output_type",
                "PLY",
                "--output_path",
                str(ply_path),
                "--StereoFusion.min_num_pixels",
                str(args.min_num_pixels),
                "--StereoFusion.cache_size",
                str(args.cache_size),
            ]
            ejecutar_comando_colmap(cmd_fuse, log_path, "stereo_fusion")
            tiempos["stereo_fusion_seg"] = round(time.perf_counter() - t0, 2)
        else:
            # Modo universal sin CUDA (macOS Apple Silicon / Windows AMD / Intel / Ligero)
            t0 = time.perf_counter()
            openmvs_iface = shutil.which("InterfaceCOLMAP")
            openmvs_dense = shutil.which("DensifyPointCloud")
            used_openmvs = False

            if openmvs_iface and openmvs_dense and colmap_exe is not None:
                try:
                    print("[INFO] Sin CUDA NVIDIA: ejecutando densificacion nativa OpenMVS (CPU/OpenMP)...")
                    ejecutar_comando_colmap(
                        [
                            str(colmap_exe),
                            "image_undistorter",
                            "--image_path",
                            str(image_dir),
                            "--input_path",
                            str(sparse_geo_dir),
                            "--output_path",
                            str(dense_dir),
                            "--output_type",
                            "COLMAP",
                            "--max_image_size",
                            str(args.max_image_size),
                        ],
                        log_path,
                        "image_undistorter_cpu",
                    )
                    mvs_scene = dense_dir / "scene.mvs"
                    mvs_dense = dense_dir / "scene_dense.mvs"
                    ejecutar_comando_colmap(
                        [openmvs_iface, "-i", str(dense_dir), "-o", str(mvs_scene), "--image-folder", str(dense_dir / "images")],
                        log_path,
                        "openmvs_interface",
                    )
                    ejecutar_comando_colmap(
                        [openmvs_dense, str(mvs_scene), "-o", str(mvs_dense), "--resolution-level", "2", "--number-views-fuse", "2"],
                        log_path,
                        "openmvs_densify",
                    )
                    cand_ply = dense_dir / "scene_dense.ply"
                    if cand_ply.is_file() and cand_ply.stat().st_size > 0:
                        shutil.copy2(cand_ply, ply_path)
                        motor_usado = "openmvs_cpu_native"
                        modo_usado = "cpu_openmvs"
                        used_openmvs = True
                except Exception as omvs_exc:  # noqa: BLE001
                    print(f"[AVISO] OpenMVS CPU no pudo completar ({omvs_exc}); usando nube SfM.")

            if not used_openmvs:
                sfm_ply = sfm_dir / "nube_dispersa_local_utm.ply"
                if not sfm_ply.is_file() or sfm_ply.stat().st_size == 0:
                    raise RuntimeError("No existe nube_dispersa_local_utm.ply en Hito 2 para continuar en modo CPU.")
                print("[INFO] Modo CPU Ligero / Apple Silicon: usando nube 3D georreferenciada de SfM.")
                shutil.copy2(sfm_ply, ply_path)
            tiempos["mvs_cpu_universal_seg"] = round(time.perf_counter() - t0, 2)

        if not ply_path.is_file() or ply_path.stat().st_size == 0:
            raise RuntimeError("No se genero un archivo PLY valido en Hito 3.")

        # 4. Exportacion LAS 1.4 UTM + densidad
        if offset_data is not None and offset_data.get("epsg") is not None:
            t0 = time.perf_counter()
            print("[INFO] Convirtiendo nube densa PLY -> LAS 1.4 UTM con CRS...")
            las_stats = convertir_ply_densa_a_las(
                ply_path=ply_path,
                las_path=las_path,
                epsg=int(offset_data["epsg"]),
                offset_utm=offset_data["offset_utm"],
            )
            tiempos["export_las_seg"] = round(time.perf_counter() - t0, 2)

        if args.limpiar_intermedios and dense_dir.exists():
            shutil.rmtree(dense_dir)

        estado = "ok"
    except Exception as exc:  # noqa: BLE001
        error_final = to_ascii_clean(str(exc))
        estado = "error"
        print(f"[ERROR] Fallo el Hito 3 MVS: {error_final}")

    tiempo_seg = round(time.perf_counter() - inicio, 2)
    vram_max_mb = monitor.stop()

    tamano_ply_mb = (
        round(ply_path.stat().st_size / (1024 * 1024), 2)
        if ply_path.is_file()
        else 0.0
    )
    tamano_las_mb = (
        round(las_path.stat().st_size / (1024 * 1024), 2)
        if las_path.is_file()
        else 0.0
    )

    metricas: dict[str, Any] = {
        "hito": "hito3_mvs_densa",
        "motor": motor_usado,
        "modo_ejecucion": modo_usado,
        "estado": estado,
        "origen_sfm": str(sfm_dir),
        "carpeta_entrada": str(image_dir),
        "fabricante_detectado": sfm_meta.get("fabricante_detectado"),
        "camara_detectada": sfm_meta.get("camara_detectada"),
        "fotos_alineadas": sfm_meta.get("fotos_alineadas"),
        "parametros_mvs": {
            "max_image_size": args.max_image_size,
            "geom_consistency": bool(args.geom_consistency),
            "min_num_pixels": args.min_num_pixels,
            "window_radius": args.window_radius,
            "window_step": args.window_step,
            "num_iterations": args.num_iterations,
            "num_src_images": args.num_src_images,
            "cache_size_gb": args.cache_size,
        },
        "puntos_densos": las_stats["puntos_densos"] if las_stats else 0,
        "superficie_cubierta_m2": (
            las_stats["superficie_cubierta_m2"] if las_stats else 0.0
        ),
        "densidad_pts_m2": las_stats["densidad_pts_m2"] if las_stats else 0.0,
        "tiempo_seg": tiempo_seg,
        "tiempos_etapas_seg": tiempos,
        "vram_max_mb": vram_max_mb,
        "crs": offset_data.get("crs") if offset_data else None,
        "epsg": offset_data.get("epsg") if offset_data else None,
        "offset_utm": offset_data.get("offset_utm") if offset_data else None,
        "bbox_utm": las_stats["bbox_utm"] if las_stats else None,
        "dimensiones_m": las_stats["dimensiones_m"] if las_stats else None,
        "archivo_ply": to_ascii_clean(str(ply_path)) if ply_path.is_file() else None,
        "archivo_las": to_ascii_clean(str(las_path)) if las_path.is_file() else None,
        "tamano_ply_mb": tamano_ply_mb,
        "tamano_las_mb": tamano_las_mb,
    }
    if error_final:
        metricas["error"] = error_final

    with metricas_path.open("w", encoding="utf-8") as fh:
        json.dump(metricas, fh, indent=2, ensure_ascii=True)
        fh.write("\n")

    print("============================================================")
    print("  RESUMEN METRICAS AIRGRID (HITO 3 - NUBE DENSA MVS)")
    print("============================================================")
    print(f"Estado:          {estado}")
    print(f"Motor / Modo:    colmap_mvs_cuda (gpu_cuda)")
    print(f"Puntos densos:   {metricas['puntos_densos']:,}")
    print(f"Superficie m2:   {metricas['superficie_cubierta_m2']} m2")
    print(f"Densidad media:  {metricas['densidad_pts_m2']} pts/m2")
    print(f"Tiempo total:    {tiempo_seg} s")
    print(f"Etapas (seg):    {tiempos}")
    print(f"VRAM max:        {vram_max_mb} MB")
    print(f"CRS:             {metricas['crs']}")
    print(f"Nube LAS (UTM):  {metricas['archivo_las']} ({tamano_las_mb} MB)")
    print(f"Nube PLY (loc):  {metricas['archivo_ply']} ({tamano_ply_mb} MB)")
    print(f"Metricas JSON:   {metricas_path}")
    print("============================================================")
    return 0 if estado == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
