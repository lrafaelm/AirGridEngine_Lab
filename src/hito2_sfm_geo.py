"""Hito 2 de AirGrid Engine Lab: SfM optimizado (OPENCV + pose_prior/global_mapper) y georreferenciacion UTM."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from georef_utils import (
    escribir_ref_images_colmap,
    evaluar_rmse_camaras,
    exportar_nube_las,
    extraer_gps_carpeta,
    extraer_parametros_camara_xmp,
    guardar_json_atomico,
    inyectar_priors_cartesianos_db,
    proyectar_poses_utm,
    to_ascii_clean,
)
from hito1_alineado import (
    MonitorVRAM,
    consultar_vram_usada_mb,
    contar_imagenes,
    ejecutar_comando_colmap,
    limpiar_workspace_sfm,
    localizar_colmap_cuda,
    obtener_metadatos_camara,
    seleccionar_mejor_modelo,
)


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_DIR = ROOT_DIR / "datasets" / "03_patron_referencia"
SALIDAS_DIR = ROOT_DIR / "salidas"


def detectar_consistencia_camara(carpeta: Path) -> bool:
    """Lee consistencia_camara desde manifiesto_muestra.json si existe."""
    manifiesto = carpeta / "manifiesto_muestra.json"
    if manifiesto.is_file():
        try:
            with manifiesto.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            return bool(data.get("consistencia_camara", False))
        except Exception:  # noqa: BLE001
            return False
    return True


def copiar_modelo_dir(src_dir: Path, dst_dir: Path) -> None:
    """Copia un modelo binario COLMAP completo hacia sparse_geo/."""
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    shutil.copytree(src_dir, dst_dir)


def ejecutar_pipeline_colmap(
    colmap_exe: Path,
    input_dir: Path,
    output_dir: Path,
    usar_gpu: bool,
    single_camera: bool,
    camera_model: str,
    camera_params_csv: str | None,
    matcher_mode: str,
    mapper_mode: str,
    spatial_vecinos: int,
    spatial_dist_m: float,
    poses_proyectadas: list[dict[str, Any]] | None,
    ref_txt_path: Path | None,
    prior_std_xy: float,
    prior_std_z: float,
    max_error_alineado: float,
    refinar_focal: bool,
    max_image_size: int = 0,
) -> dict[str, Any]:
    """Ejecuta el pipeline COLMAP completo (SfM + georreferenciacion UTM + export PLY)."""
    db_path = output_dir / "database.db"
    sparse_dir = output_dir / "sparse"
    sparse_geo_dir = output_dir / "sparse_geo"
    ply_path = output_dir / "nube_dispersa_local_utm.ply"
    transform_path = output_dir / "sim3_transform.txt"
    log_path = output_dir / ("colmap_hito2_gpu.log" if usar_gpu else "colmap_hito2_cpu.log")
    gpu_flag = "1" if usar_gpu else "0"

    limpiar_workspace_sfm(db_path, sparse_dir)
    if sparse_geo_dir.exists():
        shutil.rmtree(sparse_geo_dir)
    sparse_geo_dir.mkdir(parents=True, exist_ok=True)

    tiempos: dict[str, float] = {}

    # 1. feature_extractor
    t0 = time.perf_counter()
    cmd_extract = [
        str(colmap_exe),
        "feature_extractor",
        "--database_path",
        str(db_path),
        "--image_path",
        str(input_dir),
        "--ImageReader.single_camera",
        "1" if single_camera else "0",
        "--ImageReader.camera_model",
        camera_model,
        "--FeatureExtraction.use_gpu",
        gpu_flag,
    ]
    if camera_params_csv:
        cmd_extract += ["--ImageReader.camera_params", camera_params_csv]
    if max_image_size and max_image_size > 0:
        cmd_extract += ["--FeatureExtraction.max_image_size", str(int(max_image_size))]
    if usar_gpu:
        cmd_extract += ["--FeatureExtraction.gpu_index", "0"]
    ejecutar_comando_colmap(cmd_extract, log_path, "feature_extractor")
    tiempos["feature_extractor_seg"] = round(time.perf_counter() - t0, 2)

    # 2. matcher (spatial o exhaustive)
    t0 = time.perf_counter()
    if matcher_mode == "spatial":
        cmd_match = [
            str(colmap_exe),
            "spatial_matcher",
            "--database_path",
            str(db_path),
            "--FeatureMatching.use_gpu",
            gpu_flag,
            "--SpatialMatching.ignore_z",
            "1",
            "--SpatialMatching.max_num_neighbors",
            str(spatial_vecinos),
            "--SpatialMatching.max_distance",
            str(spatial_dist_m),
        ]
        if usar_gpu:
            cmd_match += ["--FeatureMatching.gpu_index", "0"]
        ejecutar_comando_colmap(cmd_match, log_path, "spatial_matcher")
        tiempos["matcher_seg"] = round(time.perf_counter() - t0, 2)
    else:
        cmd_match = [
            str(colmap_exe),
            "exhaustive_matcher",
            "--database_path",
            str(db_path),
            "--FeatureMatching.use_gpu",
            gpu_flag,
        ]
        if usar_gpu:
            cmd_match += ["--FeatureMatching.gpu_index", "0"]
        ejecutar_comando_colmap(cmd_match, log_path, "exhaustive_matcher")
        tiempos["matcher_seg"] = round(time.perf_counter() - t0, 2)

    # 3. mapper (pose_prior | global | incremental)
    t0 = time.perf_counter()
    modelo_ya_georref = False

    if mapper_mode == "pose_prior" and poses_proyectadas:
        n_priors = inyectar_priors_cartesianos_db(
            db_path=db_path,
            poses_proyectadas=poses_proyectadas,
            std_xy_m=prior_std_xy,
            std_z_m=prior_std_z,
        )
        print(
            f"[INFO] Priors UTM cartesianos inyectados en database.db: {n_priors} "
            f"(std_xy={prior_std_xy} m, std_z={prior_std_z} m)"
        )
        cmd_mapper = [
            str(colmap_exe),
            "pose_prior_mapper",
            "--database_path",
            str(db_path),
            "--image_path",
            str(input_dir),
            "--output_path",
            str(sparse_dir),
            "--overwrite_priors_covariance",
            "1",
            "--prior_position_std_x",
            str(prior_std_xy),
            "--prior_position_std_y",
            str(prior_std_xy),
            "--prior_position_std_z",
            str(prior_std_z),
            "--use_robust_loss_on_prior_position",
            "0",
            "--Mapper.ba_refine_focal_length",
            "1" if refinar_focal else "0",
        ]
        ejecutar_comando_colmap(cmd_mapper, log_path, "pose_prior_mapper")
        modelo_ya_georref = True
    elif mapper_mode == "global":
        cmd_mapper = [
            str(colmap_exe),
            "global_mapper",
            "--database_path",
            str(db_path),
            "--image_path",
            str(input_dir),
            "--output_path",
            str(sparse_dir),
            "--GlobalMapper.gp_use_gpu",
            gpu_flag,
            "--GlobalMapper.ba_ceres_use_gpu",
            gpu_flag,
            "--GlobalMapper.ba_refine_focal_length",
            "1" if refinar_focal else "0",
        ]
        if usar_gpu:
            cmd_mapper += [
                "--GlobalMapper.gp_gpu_index",
                "0",
                "--GlobalMapper.ba_gpu_index",
                "0",
            ]
        ejecutar_comando_colmap(cmd_mapper, log_path, "global_mapper")
    else:
        cmd_mapper = [
            str(colmap_exe),
            "mapper",
            "--database_path",
            str(db_path),
            "--image_path",
            str(input_dir),
            "--output_path",
            str(sparse_dir),
            "--Mapper.ba_refine_focal_length",
            "1" if refinar_focal else "0",
        ]
        ejecutar_comando_colmap(cmd_mapper, log_path, "mapper")

    tiempos["mapper_seg"] = round(time.perf_counter() - t0, 2)

    mejor_dir, fotos_alineadas, puntos_3d = seleccionar_mejor_modelo(sparse_dir)

    # 4. Georreferenciacion final en sparse_geo/
    modelo_final_dir = mejor_dir
    georref_ok = False
    metodo_alineado = "sin_gps"

    if modelo_ya_georref:
        copiar_modelo_dir(mejor_dir, sparse_geo_dir)
        modelo_final_dir = sparse_geo_dir
        georref_ok = True
        metodo_alineado = f"pose_prior_ba_utm_std_{prior_std_xy}m_{prior_std_z}m"
        tiempos["model_aligner_seg"] = 0.0
    elif ref_txt_path is not None and ref_txt_path.is_file():
        t0 = time.perf_counter()
        cmd_align = [
            str(colmap_exe),
            "model_aligner",
            "--input_path",
            str(mejor_dir),
            "--output_path",
            str(sparse_geo_dir),
            "--ref_images_path",
            str(ref_txt_path),
            "--ref_is_gps",
            "0",
            "--alignment_type",
            "custom",
            "--alignment_max_error",
            str(max_error_alineado),
            "--transform_path",
            str(transform_path),
        ]
        try:
            ejecutar_comando_colmap(cmd_align, log_path, "model_aligner_ransac")
            metodo_alineado = f"ransac_max_{max_error_alineado}m"
            georref_ok = True
            modelo_final_dir = sparse_geo_dir
        except RuntimeError as exc:
            print(
                f"[AVISO] model_aligner con max_error={max_error_alineado}m fallo "
                f"({to_ascii_clean(str(exc))}). Reintentando con ajuste global..."
            )
            cmd_align_lsq = [
                str(colmap_exe),
                "model_aligner",
                "--input_path",
                str(mejor_dir),
                "--output_path",
                str(sparse_geo_dir),
                "--ref_images_path",
                str(ref_txt_path),
                "--ref_is_gps",
                "0",
                "--alignment_type",
                "custom",
                "--alignment_max_error",
                "0",
                "--transform_path",
                str(transform_path),
            ]
            ejecutar_comando_colmap(cmd_align_lsq, log_path, "model_aligner_global")
            metodo_alineado = "sim3_global_lsq"
            georref_ok = True
            modelo_final_dir = sparse_geo_dir
        tiempos["model_aligner_seg"] = round(time.perf_counter() - t0, 2)

    # 5. Export PLY
    t0 = time.perf_counter()
    cmd_export = [
        str(colmap_exe),
        "model_converter",
        "--input_path",
        str(modelo_final_dir),
        "--output_path",
        str(ply_path),
        "--output_type",
        "PLY",
    ]
    ejecutar_comando_colmap(cmd_export, log_path, "model_converter")
    tiempos["export_ply_seg"] = round(time.perf_counter() - t0, 2)

    return {
        "fotos_alineadas": fotos_alineadas,
        "puntos_3d": puntos_3d,
        "modelo_final_dir": modelo_final_dir,
        "ply_path": ply_path,
        "georref_ok": georref_ok,
        "metodo_alineado": metodo_alineado,
        "tiempos_etapas_seg": tiempos,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Hito 2 AirGrid Engine: SfM optimizado (OPENCV + pose_prior/global_mapper) "
            "y georreferenciacion UTM metrica con reporte RMSE y exportacion LAS 1.4."
        )
    )
    parser.add_argument(
        "--entrada",
        default=str(DEFAULT_INPUT_DIR),
        help="Carpeta de fotos de entrada (defecto: datasets/03_patron_referencia).",
    )
    parser.add_argument(
        "--camera-model",
        choices=["OPENCV", "SIMPLE_RADIAL", "RADIAL"],
        default="OPENCV",
        help="Modelo de camara COLMAP (defecto: OPENCV para eliminar efecto domo).",
    )
    parser.add_argument(
        "--mapper",
        choices=["auto", "pose_prior", "global", "incremental"],
        default="auto",
        help="Motor SfM (defecto: auto -> pose_prior si hay GPS para maxima precision Z).",
    )
    parser.add_argument(
        "--matcher",
        choices=["auto", "spatial", "exhaustive"],
        default="auto",
        help="Estrategia de emparejamiento (defecto: auto -> spatial si hay GPS).",
    )
    parser.add_argument(
        "--spatial-vecinos",
        type=int,
        default=30,
        help="Numero maximo de vecinos para spatial_matcher (defecto: 30).",
    )
    parser.add_argument(
        "--spatial-dist-m",
        type=float,
        default=150.0,
        help="Distancia maxima en metros para spatial_matcher (defecto: 150.0).",
    )
    parser.add_argument(
        "--single-camera",
        choices=["auto", "on", "off"],
        default="auto",
        help="Compartir intrinsecos de camara (defecto: auto segun consistencia_camara).",
    )
    parser.add_argument(
        "--refinar-focal",
        choices=["auto", "on", "off"],
        default="auto",
        help="Refinar focal en BA (defecto: auto -> off si hay CalibratedFocalLength en XMP).",
    )
    parser.add_argument(
        "--prior-std-xy",
        type=float,
        default=0.15,
        help="Desviacion estandar XY (m) para priors en pose_prior_mapper (defecto: 0.15).",
    )
    parser.add_argument(
        "--prior-std-z",
        type=float,
        default=0.15,
        help="Desviacion estandar Z (m) para priors en pose_prior_mapper (defecto: 0.15).",
    )
    parser.add_argument(
        "--epsg",
        type=int,
        default=None,
        help="Codigo EPSG UTM destino (defecto: deteccion automatica WGS84/UTM).",
    )
    parser.add_argument(
        "--max-error-alineado",
        type=float,
        default=5.0,
        help="Umbral RANSAC en metros para model_aligner (defecto: 5.0).",
    )
    parser.add_argument(
        "--max-image-size",
        type=int,
        default=0,
        help="Resolucion maxima opcional en pixeles para extraccion SIFT (0=nativa).",
    )
    parser.add_argument(
        "--forzar-cpu",
        action="store_true",
        help="Fuerza ejecucion en modo CPU.",
    )
    parser.add_argument(
        "--salida",
        default=None,
        help="Carpeta de salida explicita (defecto: salidas/hito2_geo_<timestamp>).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_dir = Path(args.entrada).resolve()
    if not input_dir.is_dir():
        print(f"[ERROR] La carpeta de entrada no existe: {input_dir}")
        return 1

    fotos_totales = contar_imagenes(input_dir)
    if fotos_totales == 0:
        print(f"[ERROR] No se encontraron imagenes en: {input_dir}")
        return 1

    colmap_exe, colmap_cuda = localizar_colmap_cuda()
    if colmap_exe is None:
        print("[ERROR] No se encontro binario COLMAP en bin/colmap/.")
        return 1

    meta_camara = obtener_metadatos_camara(input_dir)
    consistente = detectar_consistencia_camara(input_dir)
    if args.single_camera == "on":
        usar_single_camera = True
    elif args.single_camera == "off":
        usar_single_camera = False
    else:
        usar_single_camera = consistente

    # Inicializar OPENCV desde calibracion XMP de fabrica si existe y single_camera esta activo
    xmp_cam = extraer_parametros_camara_xmp(input_dir)
    rtk_fijo = bool(xmp_cam and xmp_cam.get("rtk_flag") == "50")
    camera_params_csv: str | None = None
    if usar_single_camera and args.camera_model == "OPENCV" and xmp_cam is not None:
        camera_params_csv = (
            f"{xmp_cam['fx']},{xmp_cam['fy']},{xmp_cam['cx']},{xmp_cam['cy']},0,0,0,0"
        )

    prior_std_xy = 0.03 if (rtk_fijo and args.prior_std_xy == 0.15) else args.prior_std_xy
    prior_std_z = 0.05 if (rtk_fijo and args.prior_std_z == 0.15) else args.prior_std_z

    if args.refinar_focal == "on":
        refinar_focal = True
    elif args.refinar_focal == "off":
        refinar_focal = False
    else:
        refinar_focal = camera_params_csv is None

    poses_gps = extraer_gps_carpeta(input_dir)
    tiene_gps_suficiente = len(poses_gps) >= 3

    if args.matcher == "auto":
        matcher_mode = "spatial" if tiene_gps_suficiente else "exhaustive"
    else:
        matcher_mode = args.matcher
        if matcher_mode == "spatial" and not tiene_gps_suficiente:
            print(
                "[AVISO] Se solicito spatial_matcher pero hay <3 fotos con GPS. "
                "Cambiando a exhaustive_matcher."
            )
            matcher_mode = "exhaustive"

    if args.mapper == "auto":
        mapper_mode = "pose_prior" if tiene_gps_suficiente else "global"
    else:
        mapper_mode = args.mapper
        if mapper_mode == "pose_prior" and not tiene_gps_suficiente:
            print("[AVISO] pose_prior requiere >=3 fotos con GPS. Cambiando a global_mapper.")
            mapper_mode = "global"

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = (
        Path(args.salida).resolve()
        if args.salida
        else (SALIDAS_DIR / f"hito2_geo_{timestamp}")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    metricas_path = output_dir / "metricas_airgrid.json"

    geo_info: dict[str, Any] | None = None
    ref_txt_path: Path | None = None
    offset_json_path = output_dir / "offset_utm.json"

    if tiene_gps_suficiente:
        geo_info = proyectar_poses_utm(poses_gps, epsg_forzado=args.epsg)
        ref_txt_path = escribir_ref_images_colmap(
            geo_info["poses"], output_dir / "ref_images_utm_local.txt"
        )
        guardar_json_atomico(
            offset_json_path,
            {
                "crs": geo_info["crs"],
                "epsg": geo_info["epsg"],
                "crs_nombre": geo_info["crs_nombre"],
                "offset_utm": geo_info["offset_utm"],
            },
        )

    gpu_disponible = consultar_vram_usada_mb() is not None

    print("============================================================")
    print("  AIRGRID ENGINE LAB - HITO 2: SFM OPTIMIZADO + GEORREF UTM")
    print("============================================================")
    print(f"Entrada:          {input_dir} ({fotos_totales} fotos)")
    print(f"Salida:           {output_dir}")
    print(f"Modelo camara:    {args.camera_model} (single_camera={usar_single_camera})")
    print(f"Matcher / Mapper: {matcher_mode} / {mapper_mode}")
    print(f"Fotos con GPS:    {len(poses_gps)} / {fotos_totales}")
    if geo_info:
        print(f"CRS destino:      {geo_info['crs']} ({geo_info['crs_nombre']})")
        print(
            f"Offset UTM local: E0={geo_info['offset_utm']['easting_0']}, "
            f"N0={geo_info['offset_utm']['northing_0']}"
        )

    monitor = MonitorVRAM(intervalo_seg=0.25)
    monitor.start()
    inicio = time.perf_counter()

    estado = "error"
    motor = "colmap_cli_cuda"
    modo_ejecucion = "gpu_cuda"
    motivo_fallback: str | None = None
    error_final: str | None = None
    res_sfm: dict[str, Any] | None = None

    intento_gpu = False
    if not args.forzar_cpu and gpu_disponible and colmap_cuda:
        intento_gpu = True
        try:
            res_sfm = ejecutar_pipeline_colmap(
                colmap_exe=colmap_exe,
                input_dir=input_dir,
                output_dir=output_dir,
                usar_gpu=True,
                single_camera=usar_single_camera,
                camera_model=args.camera_model,
                camera_params_csv=camera_params_csv,
                matcher_mode=matcher_mode,
                mapper_mode=mapper_mode,
                spatial_vecinos=args.spatial_vecinos,
                spatial_dist_m=args.spatial_dist_m,
                poses_proyectadas=geo_info["poses"] if geo_info else None,
                ref_txt_path=ref_txt_path,
                prior_std_xy=prior_std_xy,
                prior_std_z=prior_std_z,
                max_error_alineado=args.max_error_alineado,
                refinar_focal=refinar_focal,
                max_image_size=args.max_image_size,
            )
            estado = "ok"
        except Exception as exc:  # noqa: BLE001
            motivo_fallback = to_ascii_clean(str(exc))
            print("------------------------------------------------------------")
            print("[AVISO] Fallo la ejecucion GPU CUDA en Hito 2.")
            print(f"[AVISO] Motivo: {motivo_fallback}")
            print("[AVISO] Activando fallback automatico a CPU...")
            print("------------------------------------------------------------")

    if estado != "ok":
        motor = "colmap_cli_cpu"
        modo_ejecucion = "cpu_fallback" if intento_gpu else "cpu"
        try:
            res_sfm = ejecutar_pipeline_colmap(
                colmap_exe=colmap_exe,
                input_dir=input_dir,
                output_dir=output_dir,
                usar_gpu=False,
                single_camera=usar_single_camera,
                camera_model=args.camera_model,
                camera_params_csv=camera_params_csv,
                matcher_mode=matcher_mode,
                mapper_mode=mapper_mode,
                spatial_vecinos=args.spatial_vecinos,
                spatial_dist_m=args.spatial_dist_m,
                poses_proyectadas=geo_info["poses"] if geo_info else None,
                ref_txt_path=ref_txt_path,
                prior_std_xy=prior_std_xy,
                prior_std_z=prior_std_z,
                max_error_alineado=args.max_error_alineado,
                refinar_focal=refinar_focal,
                max_image_size=args.max_image_size,
            )
            estado = "ok"
        except Exception as exc:  # noqa: BLE001
            error_final = to_ascii_clean(str(exc))
            estado = "error"
            print(f"[ERROR] Fallo el pipeline Hito 2: {error_final}")

    rmse_info: dict[str, Any] | None = None
    las_info: dict[str, Any] | None = None
    las_path: Path | None = None
    residuos_csv_path = output_dir / "residuos_camaras.csv"

    if estado == "ok" and res_sfm is not None and res_sfm["georref_ok"] and geo_info is not None:
        t_eval = time.perf_counter()
        rmse_info = evaluar_rmse_camaras(
            sparse_geo_dir=res_sfm["modelo_final_dir"],
            poses_proyectadas=geo_info["poses"],
            residuos_csv_path=residuos_csv_path,
        )
        las_path = output_dir / "nube_dispersa_utm.las"
        las_info = exportar_nube_las(
            sparse_geo_dir=res_sfm["modelo_final_dir"],
            las_path=las_path,
            epsg=geo_info["epsg"],
            offset_utm=geo_info["offset_utm"],
        )
        res_sfm["tiempos_etapas_seg"]["export_las_y_rmse_seg"] = round(
            time.perf_counter() - t_eval, 2
        )

    tiempo_seg = round(time.perf_counter() - inicio, 2)
    vram_max_mb = monitor.stop()

    fotos_alineadas = int(res_sfm["fotos_alineadas"]) if res_sfm else 0
    puntos_3d = int(res_sfm["puntos_3d"]) if res_sfm else 0
    porcentaje_alineadas = (
        round((fotos_alineadas / fotos_totales) * 100.0, 2)
        if fotos_totales > 0
        else 0.0
    )

    metricas: dict[str, Any] = {
        "hito": "hito2_sfm_geo",
        "motor": motor,
        "modo_ejecucion": modo_ejecucion,
        "camera_model": args.camera_model,
        "ba_refine_focal_length": refinar_focal,
        "matcher": matcher_mode,
        "mapper": mapper_mode,
        "single_camera": usar_single_camera,
        "fotos_totales": fotos_totales,
        "fotos_alineadas": fotos_alineadas,
        "porcentaje_alineadas": porcentaje_alineadas,
        "puntos_3d": puntos_3d,
        "tiempo_seg": tiempo_seg,
        "tiempos_etapas_seg": res_sfm["tiempos_etapas_seg"] if res_sfm else {},
        "vram_max_mb": vram_max_mb,
        "estado": estado,
        "fabricante_detectado": meta_camara["fabricante_detectado"],
        "camara_detectada": meta_camara["camara_detectada"],
        "focal_mm": meta_camara["focal_mm"],
        "resolucion_px": meta_camara["resolucion_px"],
        "gps_en_exif": meta_camara["gps_en_exif"],
        "rtk_fijo_detectado": rtk_fijo,
        "georreferenciado": bool(res_sfm and res_sfm["georref_ok"]),
        "metodo_georref": res_sfm["metodo_alineado"] if res_sfm else None,
        "crs": geo_info["crs"] if geo_info else None,
        "epsg": geo_info["epsg"] if geo_info else None,
        "offset_utm": geo_info["offset_utm"] if geo_info else None,
        "rmse_camaras": rmse_info,
        "bbox_utm": las_info["bbox_utm"] if las_info else None,
        "dimensiones_m": las_info["dimensiones_m"] if las_info else None,
        "carpeta_entrada": str(input_dir),
        "archivo_ply": str(res_sfm["ply_path"]) if res_sfm else None,
        "archivo_las": str(las_path) if las_path else None,
        "archivo_residuos_csv": (
            str(residuos_csv_path) if rmse_info else None
        ),
        "motivo_fallback": motivo_fallback,
    }
    if error_final:
        metricas["error"] = error_final

    guardar_json_atomico(metricas_path, metricas)

    print("============================================================")
    print("  RESUMEN METRICAS AIRGRID (HITO 2 - GEORREF UTM)")
    print("============================================================")
    print(f"Estado:          {estado}")
    print(f"Motor / Modo:    {motor} ({modo_ejecucion})")
    print(
        f"Config SfM:      cam={args.camera_model}, matcher={matcher_mode}, "
        f"mapper={mapper_mode}, single_camera={usar_single_camera}"
    )
    print(
        f"Fotos alineadas: {fotos_alineadas} / {fotos_totales} ({porcentaje_alineadas}%)"
    )
    print(f"Puntos 3D:       {puntos_3d}")
    print(f"Tiempo total:    {tiempo_seg} s")
    print(f"VRAM max:        {vram_max_mb} MB")
    if geo_info and rmse_info:
        print(f"CRS:             {geo_info['crs']} ({geo_info['crs_nombre']})")
        print(
            f"RMSE camaras:    XY={rmse_info['rmse_xy_m']} m, "
            f"Z={rmse_info['rmse_z_m']} m, 3D={rmse_info['rmse_3d_m']} m "
            f"(max={rmse_info['error_max_3d_m']} m)"
        )
    if las_info:
        dim = las_info["dimensiones_m"]
        print(
            f"Extension nube:  {dim['ancho_x_m']} m x {dim['largo_y_m']} m "
            f"(rango Z={dim['rango_z_m']} m)"
        )
    print(f"Nube LAS (UTM):  {las_path}")
    print(f"Nube PLY (loc):  {metricas['archivo_ply']}")
    print(f"Metricas JSON:   {metricas_path}")
    print("============================================================")
    return 0 if estado == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
