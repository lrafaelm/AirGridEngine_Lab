"""Orquestador maestro reanudable de AirGrid Engine Lab (SfM -> Georref UTM -> MVS -> GIS)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from georef_utils import guardar_json_atomico, to_ascii_clean


ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
SALIDAS_DIR = ROOT_DIR / "salidas"

PERFILES: dict[str, dict[str, Any]] = {
    "ligero": {
        "camera_model": "OPENCV",
        "mapper": "global",
        "sfm_max_image_size": 2000,
        "mvs_max_image_size": 1200,
        "mvs_geom_consistency": 0,
        "mvs_min_num_pixels": 2,
        "mvs_window_step": 2,
        "mvs_num_iterations": 3,
        "mvs_num_src_images": 6,
        "mvs_cache_size": 4,
        "dsm_gsd_cm": 20.0,
        "ortho_gsd_cm": 20.0,
        "radio_mdt_m": 3.0,
    },
    "rapido": {
        "camera_model": "OPENCV",
        "mapper": "global",
        "sfm_max_image_size": 0,
        "mvs_max_image_size": 1600,
        "mvs_geom_consistency": 0,
        "mvs_min_num_pixels": 3,
        "mvs_window_step": 2,
        "mvs_num_iterations": 3,
        "mvs_num_src_images": 8,
        "mvs_cache_size": 8,
        "dsm_gsd_cm": 15.0,
        "ortho_gsd_cm": 15.0,
        "radio_mdt_m": 3.0,
    },
    "estandar": {
        "camera_model": "OPENCV",
        "mapper": "pose_prior",
        "sfm_max_image_size": 0,
        "mvs_max_image_size": 2000,
        "mvs_geom_consistency": 1,
        "mvs_min_num_pixels": 3,
        "mvs_window_step": 2,
        "mvs_num_iterations": 4,
        "mvs_num_src_images": 10,
        "mvs_cache_size": 16,
        "dsm_gsd_cm": 10.0,
        "ortho_gsd_cm": 10.0,
        "radio_mdt_m": 3.0,
    },
    "alta": {
        "camera_model": "OPENCV",
        "mapper": "pose_prior",
        "sfm_max_image_size": 0,
        "mvs_max_image_size": 3200,
        "mvs_geom_consistency": 1,
        "mvs_min_num_pixels": 4,
        "mvs_window_step": 1,
        "mvs_num_iterations": 5,
        "mvs_num_src_images": 16,
        "mvs_cache_size": 16,
        "dsm_gsd_cm": 5.0,
        "ortho_gsd_cm": 5.0,
        "radio_mdt_m": 3.0,
    },
}

ORDEN_ETAPAS = ["diagnostico", "sfm_geo", "mvs_densa", "productos_gis"]
HASTA_INDICE = {
    "sfm": 1,
    "mvs": 2,
    "gis": 3,
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def emitir_progreso(
    run_dir: Path,
    pct: int,
    etapa: str,
    mensaje: str,
    estado_global: str = "en_progreso",
) -> None:
    """Emite linea parseable para UI AirGrid y persiste progreso.json de forma atomica."""
    pct_clamped = max(0, min(100, int(pct)))
    msg_ascii = to_ascii_clean(mensaje)
    print(f"AIRGRID_PROGRESS|{pct_clamped}|{etapa}|{msg_ascii}", flush=True)
    guardar_json_atomico(
        run_dir / "progreso.json",
        {
            "pct": pct_clamped,
            "etapa": etapa,
            "mensaje": msg_ascii,
            "estado_global": estado_global,
            "timestamp_utc": utc_now_iso(),
        },
    )


def ejecutar_subproceso(cmd: list[str], titulo: str) -> float:
    """Ejecuta un modulo Python del pipeline transmitiendo salida en vivo."""
    print("------------------------------------------------------------", flush=True)
    print(f"[ETAPA] {titulo}", flush=True)
    print("[CMD]   " + " ".join(cmd), flush=True)
    print("------------------------------------------------------------", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, check=False)
    dur = round(time.perf_counter() - t0, 2)
    if proc.returncode != 0:
        raise RuntimeError(f"La etapa '{titulo}' fallo con codigo de salida {proc.returncode}.")
    return dur


def cargar_o_crear_checkpoint(
    run_dir: Path,
    entrada: str | None,
    perfil: str,
    gcps: str | None,
    epsg: int | None,
    forzar_cpu: bool,
    limpiar_intermedios: bool,
    reanudar: bool,
) -> dict[str, Any]:
    """Carga checkpoint.json existente o crea uno nuevo de forma atomica."""
    ckpt_path = run_dir / "checkpoint.json"
    if reanudar:
        if not ckpt_path.is_file():
            raise FileNotFoundError(
                f"No existe checkpoint.json para reanudar en: {run_dir}"
            )
        with ckpt_path.open("r", encoding="utf-8") as fh:
            ckpt = json.load(fh)
        ckpt["ultima_reanudacion_utc"] = utc_now_iso()
        guardar_json_atomico(ckpt_path, ckpt)
        return ckpt

    if not entrada:
        raise ValueError("Debe especificar --entrada para iniciar una nueva ejecucion.")

    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "run_id": to_ascii_clean(run_dir.name),
        "creado_utc": utc_now_iso(),
        "ultima_actualizacion_utc": utc_now_iso(),
        "carpeta_entrada": str(Path(entrada).resolve()),
        "perfil": perfil,
        "parametros_perfil": PERFILES[perfil],
        "gcps": str(Path(gcps).resolve()) if gcps else None,
        "epsg": epsg,
        "forzar_cpu": bool(forzar_cpu),
        "limpiar_intermedios": bool(limpiar_intermedios),
        "estado_global": "en_progreso",
        "etapas": {
            nombre: {
                "estado": "pending",
                "tiempo_seg": 0.0,
                "carpeta": None,
                "metricas": None,
                "error": None,
            }
            for nombre in ORDEN_ETAPAS
        },
    }
    guardar_json_atomico(ckpt_path, ckpt)
    return ckpt


def actualizar_etapa(
    run_dir: Path,
    ckpt: dict[str, Any],
    etapa: str,
    estado: str,
    tiempo_seg: float | None = None,
    carpeta: Path | None = None,
    metricas_path: Path | None = None,
    error: str | None = None,
) -> None:
    """Persiste el estado de una etapa de forma atomica en checkpoint.json."""
    info = ckpt["etapas"][etapa]
    info["estado"] = estado
    if tiempo_seg is not None:
        info["tiempo_seg"] = round(float(tiempo_seg), 2)
    if carpeta is not None:
        info["carpeta"] = str(carpeta)
    if metricas_path is not None and metricas_path.is_file():
        info["metricas"] = str(metricas_path)
    info["error"] = to_ascii_clean(error) if error else None
    ckpt["ultima_actualizacion_utc"] = utc_now_iso()
    guardar_json_atomico(run_dir / "checkpoint.json", ckpt)


def consolidar_reporte(run_dir: Path, ckpt: dict[str, Any]) -> Path:
    """Genera metricas_airgrid_completo.json unificando las metricas de todas las etapas."""
    resumen: dict[str, Any] = {
        "run_id": ckpt["run_id"],
        "estado_global": ckpt["estado_global"],
        "perfil": ckpt["perfil"],
        "carpeta_entrada": ckpt["carpeta_entrada"],
        "timestamp_utc": utc_now_iso(),
        "tiempo_total_seg": round(
            sum(float(v.get("tiempo_seg", 0.0)) for v in ckpt["etapas"].values()), 2
        ),
        "etapas": {},
    }
    for nombre, info in ckpt["etapas"].items():
        bloque: dict[str, Any] = {
            "estado": info["estado"],
            "tiempo_seg": info["tiempo_seg"],
            "carpeta": info["carpeta"],
        }
        m_path = info.get("metricas")
        if m_path and Path(m_path).is_file():
            with Path(m_path).open("r", encoding="utf-8") as fh:
                bloque["detalle"] = json.load(fh)
        resumen["etapas"][nombre] = bloque

    out_path = run_dir / "metricas_airgrid_completo.json"
    guardar_json_atomico(out_path, resumen)
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Orquestador maestro reanudable de AirGrid Engine Lab "
            "(SfM -> Georref UTM -> MVS GPU -> DSM/MDT/Ortomosaico GeoTIFF)."
        )
    )
    parser.add_argument(
        "--entrada",
        default=None,
        help="Carpeta de fotos de entrada (requerido si no se usa --reanudar).",
    )
    parser.add_argument(
        "--perfil",
        choices=sorted(PERFILES.keys()),
        default="estandar",
        help="Perfil de calidad/velocidad (rapido, estandar, alta; defecto: estandar).",
    )
    parser.add_argument(
        "--trabajo",
        default=None,
        help="Nombre identificador del trabajo en salidas/ (defecto: airgrid_run_<timestamp>).",
    )
    parser.add_argument(
        "--reanudar",
        default=None,
        help="Carpeta de un trabajo previo en salidas/ para retomar desde el ultimo checkpoint.",
    )
    parser.add_argument(
        "--hasta",
        choices=["sfm", "mvs", "gis"],
        default="gis",
        help="Etapa final a ejecutar (sfm, mvs o gis; defecto: gis).",
    )
    parser.add_argument(
        "--gcps",
        default=None,
        help="Archivo CSV opcional de puntos de control GCP para validacion vertical.",
    )
    parser.add_argument(
        "--epsg",
        type=int,
        default=None,
        help="Codigo EPSG UTM destino (defecto: deteccion automatica).",
    )
    parser.add_argument(
        "--forzar-cpu",
        action="store_true",
        help="Fuerza CPU en SfM (nota: MVS PatchMatchStereo requiere GPU CUDA).",
    )
    parser.add_argument(
        "--limpiar-intermedios",
        action="store_true",
        help="Elimina archivos intermedios dense/ tras exportar LAS y PLY.",
    )
    return parser.parse_args()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    args = parse_args()
    py = sys.executable

    if args.reanudar:
        run_dir = Path(args.reanudar).resolve()
        ckpt = cargar_o_crear_checkpoint(
            run_dir=run_dir,
            entrada=None,
            perfil=args.perfil,
            gcps=args.gcps,
            epsg=args.epsg,
            forzar_cpu=args.forzar_cpu,
            limpiar_intermedios=args.limpiar_intermedios,
            reanudar=True,
        )
        print(f"[INFO] Reanudando trabajo desde checkpoint: {run_dir}")
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        nombre = (
            to_ascii_clean(args.trabajo).replace(" ", "_")
            if args.trabajo
            else f"airgrid_run_{timestamp}"
        )
        run_dir = SALIDAS_DIR / nombre
        ckpt = cargar_o_crear_checkpoint(
            run_dir=run_dir,
            entrada=args.entrada,
            perfil=args.perfil,
            gcps=args.gcps,
            epsg=args.epsg,
            forzar_cpu=args.forzar_cpu,
            limpiar_intermedios=args.limpiar_intermedios,
            reanudar=False,
        )

    sfm_dir = run_dir / "01_sfm"
    mvs_dir = run_dir / "02_mvs"
    gis_dir = run_dir / "03_gis"
    params = ckpt["parametros_perfil"]
    limite_idx = HASTA_INDICE[args.hasta]

    print("============================================================")
    print("  AIRGRID ENGINE - ORQUESTADOR MAESTRO REANUDABLE")
    print("============================================================")
    print(f"Trabajo:     {run_dir}")
    print(f"Entrada:     {ckpt['carpeta_entrada']}")
    print(f"Perfil:      {ckpt['perfil']} ({params})")
    print(f"Hasta etapa: {args.hasta}")

    emitir_progreso(run_dir, 2, "inicio", "Inicializando AirGrid Engine")

    try:
        # Etapa 0: Diagnostico
        if ckpt["etapas"]["diagnostico"]["estado"] != "done":
            emitir_progreso(run_dir, 5, "diagnostico", "Verificando GPU NVIDIA y motores CUDA")
            actualizar_etapa(run_dir, ckpt, "diagnostico", "in_progress")
            dur = ejecutar_subproceso([py, str(SRC_DIR / "verificar_entorno.py")], "diagnostico")
            actualizar_etapa(
                run_dir,
                ckpt,
                "diagnostico",
                "done",
                tiempo_seg=dur,
                carpeta=ROOT_DIR / "logs",
                metricas_path=ROOT_DIR / "logs" / "entorno_info.json",
            )
        else:
            print("[SKIP] Etapa 'diagnostico' ya completada en checkpoint.")
        emitir_progreso(run_dir, 10, "diagnostico", "Diagnostico completado")

        # Etapa 1: SfM + Georreferenciacion UTM
        if limite_idx >= 1:
            if ckpt["etapas"]["sfm_geo"]["estado"] != "done":
                emitir_progreso(
                    run_dir, 15, "sfm_geo", "Ejecutando alineado SfM y georreferenciacion UTM"
                )
                actualizar_etapa(run_dir, ckpt, "sfm_geo", "in_progress", carpeta=sfm_dir)
                cmd_sfm = [
                    py,
                    str(SRC_DIR / "hito2_sfm_geo.py"),
                    "--entrada",
                    ckpt["carpeta_entrada"],
                    "--salida",
                    str(sfm_dir),
                    "--camera-model",
                    str(params.get("camera_model", "OPENCV")),
                    "--mapper",
                    str(params.get("mapper", "auto")),
                ]
                if params.get("sfm_max_image_size"):
                    cmd_sfm += ["--max-image-size", str(params["sfm_max_image_size"])]
                if ckpt.get("epsg"):
                    cmd_sfm += ["--epsg", str(ckpt["epsg"])]
                if ckpt.get("forzar_cpu"):
                    cmd_sfm += ["--forzar-cpu"]
                dur = ejecutar_subproceso(cmd_sfm, "sfm_geo")
                actualizar_etapa(
                    run_dir,
                    ckpt,
                    "sfm_geo",
                    "done",
                    tiempo_seg=dur,
                    carpeta=sfm_dir,
                    metricas_path=sfm_dir / "metricas_airgrid.json",
                )
            else:
                print("[SKIP] Etapa 'sfm_geo' ya completada en checkpoint.")
            emitir_progreso(run_dir, 40, "sfm_geo", "Alineado SfM georreferenciado completado")

        # Etapa 2: MVS Nube Densa
        if limite_idx >= 2:
            if ckpt["etapas"]["mvs_densa"]["estado"] != "done":
                emitir_progreso(run_dir, 45, "mvs_densa", "Reconstruyendo nube densa MVS en GPU CUDA")
                actualizar_etapa(run_dir, ckpt, "mvs_densa", "in_progress", carpeta=mvs_dir)
                cmd_mvs = [
                    py,
                    str(SRC_DIR / "hito3_mvs_densa.py"),
                    "--sfm-dir",
                    str(sfm_dir),
                    "--salida",
                    str(mvs_dir),
                    "--max-image-size",
                    str(params["mvs_max_image_size"]),
                    "--geom-consistency",
                    str(params["mvs_geom_consistency"]),
                    "--min-num-pixels",
                    str(params["mvs_min_num_pixels"]),
                    "--window-step",
                    str(params.get("mvs_window_step", 2)),
                    "--num-iterations",
                    str(params.get("mvs_num_iterations", 4)),
                    "--num-src-images",
                    str(params.get("mvs_num_src_images", 10)),
                    "--cache-size",
                    str(params.get("mvs_cache_size", 16)),
                ]
                if ckpt.get("forzar_cpu"):
                    cmd_mvs += ["--forzar-cpu"]
                if ckpt.get("limpiar_intermedios"):
                    cmd_mvs += ["--limpiar-intermedios"]
                dur = ejecutar_subproceso(cmd_mvs, "mvs_densa")
                actualizar_etapa(
                    run_dir,
                    ckpt,
                    "mvs_densa",
                    "done",
                    tiempo_seg=dur,
                    carpeta=mvs_dir,
                    metricas_path=mvs_dir / "metricas_airgrid.json",
                )
            else:
                print("[SKIP] Etapa 'mvs_densa' ya completada en checkpoint.")
            emitir_progreso(run_dir, 85, "mvs_densa", "Nube densa LAS 1.4 completada")

        # Etapa 3: Productos GIS (DSM, MDT, Ortomosaico)
        if limite_idx >= 3:
            if ckpt["etapas"]["productos_gis"]["estado"] != "done":
                emitir_progreso(
                    run_dir, 88, "productos_gis", "Generando DSM, MDT y Ortomosaico GeoTIFF"
                )
                actualizar_etapa(run_dir, ckpt, "productos_gis", "in_progress", carpeta=gis_dir)
                cmd_gis = [
                    py,
                    str(SRC_DIR / "hito4_productos_gis.py"),
                    "--mvs-dir",
                    str(mvs_dir),
                    "--salida",
                    str(gis_dir),
                    "--gsd-cm",
                    str(params["dsm_gsd_cm"]),
                    "--ortho-gsd-cm",
                    str(params["ortho_gsd_cm"]),
                    "--radio-mdt-m",
                    str(params["radio_mdt_m"]),
                ]
                if ckpt.get("gcps"):
                    cmd_gis += ["--gcps", ckpt["gcps"]]
                dur = ejecutar_subproceso(cmd_gis, "productos_gis")
                actualizar_etapa(
                    run_dir,
                    ckpt,
                    "productos_gis",
                    "done",
                    tiempo_seg=dur,
                    carpeta=gis_dir,
                    metricas_path=gis_dir / "metricas_airgrid.json",
                )
            else:
                print("[SKIP] Etapa 'productos_gis' ya completada en checkpoint.")

        ckpt["estado_global"] = "ok"
        guardar_json_atomico(run_dir / "checkpoint.json", ckpt)
        reporte_path = consolidar_reporte(run_dir, ckpt)
        emitir_progreso(run_dir, 100, "completado", "AirGrid Engine finalizado con exito", estado_global="ok")
        print("============================================================")
        print("  [OK] AIRGRID ENGINE COMPLETADO")
        print(f"  Reporte consolidado: {reporte_path}")
        print("============================================================")
        return 0

    except Exception as exc:  # noqa: BLE001
        err_txt = to_ascii_clean(str(exc))
        ckpt["estado_global"] = "interrumpido"
        for nombre in ORDEN_ETAPAS:
            if ckpt["etapas"][nombre]["estado"] == "in_progress":
                ckpt["etapas"][nombre]["estado"] = "failed"
                ckpt["etapas"][nombre]["error"] = err_txt
        guardar_json_atomico(run_dir / "checkpoint.json", ckpt)
        emitir_progreso(run_dir, 0, "error", err_txt, estado_global="interrumpido")
        print(f"[ERROR] Ejecucion detenida: {err_txt}")
        print(f"[INFO] Para reanudar ejecute: .venv\\Scripts\\python.exe src\\airgrid_engine.py --reanudar \"{run_dir}\"")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
