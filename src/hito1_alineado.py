"""Hito 1 de AirGrid Engine Lab: alineado SfM disperso nativo (GPU CUDA + fallback CPU)."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image
from PIL.ExifTags import IFD


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_DIR = ROOT_DIR / "datasets" / "01_rapido_20fotos"
SALIDAS_DIR = ROOT_DIR / "salidas"
BIN_COLMAP_DIR = ROOT_DIR / "bin" / "colmap"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def to_ascii(text: str) -> str:
    """Normaliza texto a ASCII puro."""
    return " ".join(text.replace("\x00", " ").encode("ascii", errors="ignore").decode("ascii").split())


def parse_float(value: Any) -> float | None:
    """Convierte racional o valor numerico a float."""
    if value is None:
        return None
    try:
        if isinstance(value, tuple) and len(value) == 2 and value[1] != 0:
            return round(float(value[0]) / float(value[1]), 4)
        return round(float(value), 4)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def obtener_metadatos_camara(carpeta: Path) -> dict[str, Any]:
    """Obtiene metadatos de camara y GPS desde manifiesto_muestra.json o EXIF."""
    manifiesto_path = carpeta / "manifiesto_muestra.json"
    if manifiesto_path.is_file():
        try:
            with manifiesto_path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            return {
                "fabricante_detectado": to_ascii(str(data.get("fabricante") or "DESCONOCIDO")),
                "camara_detectada": to_ascii(str(data.get("modelo") or "DESCONOCIDO")),
                "focal_mm": parse_float(data.get("focal_mm")),
                "resolucion_px": to_ascii(str(data.get("resolucion_px") or "DESCONOCIDA")),
                "gps_en_exif": bool(data.get("gps_en_exif", False)),
            }
        except Exception:  # noqa: BLE001
            pass

    imagenes = sorted(
        [
            p
            for p in carpeta.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        ],
        key=lambda p: p.name.lower(),
    )
    fabricantes: set[str] = set()
    modelos: set[str] = set()
    focales: set[float] = set()
    resoluciones: set[str] = set()
    con_gps = 0

    for ruta in imagenes:
        try:
            with Image.open(ruta) as img:
                w, h = img.size
                resoluciones.add(f"{w}x{h}")
                exif = img.getexif()
                if exif:
                    make = to_ascii(str(exif.get(271, "")))
                    model = to_ascii(str(exif.get(272, "")))
                    if make:
                        fabricantes.add(make)
                    if model:
                        modelos.add(model)
                    exif_ifd = exif.get_ifd(IFD.Exif)
                    focal = parse_float(exif_ifd.get(37386))
                    if focal is not None:
                        focales.add(focal)
                    gps_ifd = exif.get_ifd(IFD.GPSInfo)
                    if gps_ifd and (2 in gps_ifd and 4 in gps_ifd):
                        con_gps += 1
        except Exception:  # noqa: BLE001
            continue

    fab_list = sorted(fabricantes)
    mod_list = sorted(modelos)
    foc_list = sorted(focales)
    res_list = sorted(resoluciones)

    return {
        "fabricante_detectado": fab_list[0] if len(fab_list) == 1 else (", ".join(fab_list) or "DESCONOCIDO"),
        "camara_detectada": mod_list[0] if len(mod_list) == 1 else (", ".join(mod_list) or "DESCONOCIDO"),
        "focal_mm": foc_list[0] if len(foc_list) == 1 else None,
        "resolucion_px": res_list[0] if len(res_list) == 1 else (", ".join(res_list) or "DESCONOCIDA"),
        "gps_en_exif": bool(imagenes) and (con_gps == len(imagenes)),
    }


def contar_imagenes(carpeta: Path) -> int:
    """Cuenta imagenes soportadas en la carpeta de entrada."""
    if not carpeta.is_dir():
        return 0
    return sum(
        1
        for p in carpeta.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def consultar_vram_usada_mb() -> int | None:
    """Consulta la VRAM usada actual en MB mediante nvidia-smi."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        first = proc.stdout.strip().splitlines()[0].strip()
        return int(float(first))
    except Exception:  # noqa: BLE001
        return None


class MonitorVRAM:
    """Hilo ligero que muestrea el pico de VRAM usada durante la ejecucion."""

    def __init__(self, intervalo_seg: float = 0.25) -> None:
        self.intervalo_seg = intervalo_seg
        self.vram_max_mb: int = 0
        self.gpu_disponible: bool = False
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def _muestrear(self) -> None:
        val = consultar_vram_usada_mb()
        if val is not None:
            self.gpu_disponible = True
            if val > self.vram_max_mb:
                self.vram_max_mb = val

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            self._muestrear()
            self._stop_event.wait(self.intervalo_seg)

    def start(self) -> None:
        self._muestrear()
        if not self.gpu_disponible:
            return
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> int:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._muestrear()
        return self.vram_max_mb


def localizar_colmap_cuda() -> tuple[Path | None, bool]:
    """Localiza COLMAP nativo en Windows (bin/colmap), macOS (Homebrew/PATH) o Linux y verifica CUDA."""
    candidatos = [
        BIN_COLMAP_DIR / "bin" / "colmap.exe",
        BIN_COLMAP_DIR / "colmap.exe",
        BIN_COLMAP_DIR / "bin" / "colmap",
        ROOT_DIR.parent / "AirGridEngine_Lab" / "bin" / "colmap" / "bin" / "colmap.exe",
        ROOT_DIR.parent.parent / "AirGridEngine_Lab" / "bin" / "colmap" / "bin" / "colmap.exe",
        Path("/opt/homebrew/bin/colmap"),
        Path("/usr/local/bin/colmap"),
        Path("/usr/bin/colmap"),
    ]
    exe: Path | None = None
    for ruta in candidatos:
        if ruta.is_file():
            exe = ruta
            break
    if exe is None:
        encontrado = shutil.which("colmap")
        if encontrado:
            exe = Path(encontrado)
    if exe is None:
        return None, False

    try:
        proc = subprocess.run(
            [str(exe), "-h"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            check=False,
        )
        salida = (proc.stdout + "\n" + proc.stderr).lower()
        return exe, ("with cuda" in salida)
    except Exception:  # noqa: BLE001
        return exe, False


def limpiar_workspace_sfm(db_path: Path, sparse_dir: Path) -> None:
    """Limpia base de datos y carpeta sparse antes de un reintento limpio."""
    if db_path.exists():
        db_path.unlink()
    if sparse_dir.exists():
        shutil.rmtree(sparse_dir)
    sparse_dir.mkdir(parents=True, exist_ok=True)


def seleccionar_mejor_modelo(sparse_dir: Path) -> tuple[Path, int, int]:
    """Carga los submodelos de sparse/ con pycolmap y devuelve el mejor."""
    import pycolmap  # type: ignore[import-not-found]

    submodelos = sorted(
        [p for p in sparse_dir.iterdir() if p.is_dir()],
        key=lambda p: p.name,
    )
    mejor_dir: Path | None = None
    mejor_imgs = -1
    mejor_pts = -1

    for model_dir in submodelos:
        try:
            recon = pycolmap.Reconstruction(str(model_dir))
            n_imgs = int(recon.num_reg_images())
            n_pts = int(recon.num_points3D())
            if (n_imgs, n_pts) > (mejor_imgs, mejor_pts):
                mejor_dir = model_dir
                mejor_imgs = n_imgs
                mejor_pts = n_pts
        except Exception:  # noqa: BLE001
            continue

    if mejor_dir is None or mejor_imgs <= 0:
        raise RuntimeError("No se genero ningun modelo disperso valido en sparse/")
    return mejor_dir, mejor_imgs, mejor_pts


def ejecutar_comando_colmap(
    cmd: list[str],
    log_path: Path,
    etapa: str,
) -> None:
    """Ejecuta un paso CLI de COLMAP, guarda el log y lanza error si falla."""
    print(f"[INFO] COLMAP -> {etapa}...")
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(f"=== {etapa} ===\n")
        fh.write("CMD: " + " ".join(cmd) + "\n")
        fh.write(f"EXIT_CODE: {proc.returncode}\n")
        if proc.stdout:
            fh.write("--- STDOUT ---\n" + to_ascii(proc.stdout) + "\n")
        if proc.stderr:
            fh.write("--- STDERR ---\n" + to_ascii(proc.stderr) + "\n")
        fh.write("\n")

    if proc.returncode != 0:
        resumen_err = to_ascii(proc.stderr or proc.stdout)
        ultimas = " | ".join(resumen_err.splitlines()[-4:]) if resumen_err else ""
        raise RuntimeError(
            f"Fallo en COLMAP {etapa} (codigo={proc.returncode}): {ultimas[:260]}"
        )


def ejecutar_sfm_colmap_cli(
    colmap_exe: Path,
    input_dir: Path,
    output_dir: Path,
    usar_gpu: bool,
) -> tuple[int, int, Path]:
    """Ejecuta pipeline SfM disperso usando el binario nativo COLMAP."""
    db_path = output_dir / "database.db"
    sparse_dir = output_dir / "sparse"
    ply_path = output_dir / "nube_dispersa.ply"
    log_name = "colmap_gpu.log" if usar_gpu else "colmap_cpu.log"
    log_path = output_dir / log_name
    gpu_flag = "1" if usar_gpu else "0"

    limpiar_workspace_sfm(db_path, sparse_dir)

    cmd_extract = [
        str(colmap_exe),
        "feature_extractor",
        "--database_path",
        str(db_path),
        "--image_path",
        str(input_dir),
        "--FeatureExtraction.use_gpu",
        gpu_flag,
    ]
    if usar_gpu:
        cmd_extract += ["--FeatureExtraction.gpu_index", "0"]
    ejecutar_comando_colmap(cmd_extract, log_path, "feature_extractor")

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

    cmd_mapper = [
        str(colmap_exe),
        "mapper",
        "--database_path",
        str(db_path),
        "--image_path",
        str(input_dir),
        "--output_path",
        str(sparse_dir),
    ]
    ejecutar_comando_colmap(cmd_mapper, log_path, "mapper")

    mejor_dir, fotos_alineadas, puntos_3d = seleccionar_mejor_modelo(sparse_dir)

    cmd_export = [
        str(colmap_exe),
        "model_converter",
        "--input_path",
        str(mejor_dir),
        "--output_path",
        str(ply_path),
        "--output_type",
        "PLY",
    ]
    ejecutar_comando_colmap(cmd_export, log_path, "model_converter")

    if not ply_path.is_file() or ply_path.stat().st_size == 0:
        raise RuntimeError("El archivo PLY exportado esta vacio o no existe.")
    return fotos_alineadas, puntos_3d, ply_path


def ejecutar_sfm_pycolmap(
    input_dir: Path,
    output_dir: Path,
    usar_gpu: bool,
) -> tuple[int, int, Path]:
    """Ejecuta pipeline SfM disperso usando la libreria pycolmap en .venv."""
    import pycolmap  # type: ignore[import-not-found]

    db_path = output_dir / "database.db"
    sparse_dir = output_dir / "sparse"
    ply_path = output_dir / "nube_dispersa.ply"
    limpiar_workspace_sfm(db_path, sparse_dir)

    device = pycolmap.Device.cuda if usar_gpu else pycolmap.Device.cpu
    etiqueta = "GPU CUDA" if usar_gpu else "CPU"

    print(f"[INFO] pycolmap ({etiqueta}) -> extract_features...")
    pycolmap.extract_features(
        database_path=str(db_path),
        image_path=str(input_dir),
        device=device,
    )

    print(f"[INFO] pycolmap ({etiqueta}) -> match_exhaustive...")
    pycolmap.match_exhaustive(
        database_path=str(db_path),
        device=device,
    )

    print(f"[INFO] pycolmap ({etiqueta}) -> incremental_mapping...")
    reconstructions = pycolmap.incremental_mapping(
        database_path=str(db_path),
        image_path=str(input_dir),
        output_path=str(sparse_dir),
    )

    if not reconstructions:
        raise RuntimeError("pycolmap no produjo ninguna reconstruccion dispersa.")

    mejor_recon = max(
        reconstructions.values(),
        key=lambda r: (int(r.num_reg_images()), int(r.num_points3D())),
    )
    fotos_alineadas = int(mejor_recon.num_reg_images())
    puntos_3d = int(mejor_recon.num_points3D())

    print(f"[INFO] Exportando nube dispersa PLY -> {ply_path}")
    mejor_recon.export_PLY(str(ply_path))

    if not ply_path.is_file() or ply_path.stat().st_size == 0:
        raise RuntimeError("El archivo PLY exportado por pycolmap esta vacio.")
    return fotos_alineadas, puntos_3d, ply_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hito 1 AirGrid Engine: alineado SfM disperso nativo."
    )
    parser.add_argument(
        "entrada_posicional",
        nargs="?",
        default=None,
        help="Carpeta de fotos de entrada (opcional, por defecto datasets/01_rapido_20fotos).",
    )
    parser.add_argument(
        "--entrada",
        dest="entrada_flag",
        default=None,
        help="Carpeta de fotos de entrada.",
    )
    parser.add_argument(
        "--forzar-cpu",
        action="store_true",
        help="Fuerza ejecucion en modo CPU omitiendo aceleracion GPU CUDA.",
    )
    parser.add_argument(
        "--prefijo-salida",
        default=None,
        help="Prefijo de carpeta en salidas/ (defecto automatico: hito1 o hito1_patron).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    entrada_arg = args.entrada_flag or args.entrada_posicional
    input_dir = Path(entrada_arg).resolve() if entrada_arg else DEFAULT_INPUT_DIR

    if not input_dir.is_dir():
        print(f"[ERROR] La carpeta de entrada no existe: {input_dir}")
        return 1

    fotos_totales = contar_imagenes(input_dir)
    if fotos_totales == 0:
        print(f"[ERROR] No se encontraron imagenes en: {input_dir}")
        return 1

    meta_camara = obtener_metadatos_camara(input_dir)

    if args.prefijo_salida:
        prefijo = to_ascii(args.prefijo_salida).replace(" ", "_")
    elif "patron" in input_dir.name.lower():
        prefijo = "hito1_patron"
    else:
        prefijo = "hito1"

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = SALIDAS_DIR / f"{prefijo}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    metricas_path = output_dir / "metricas_airgrid.json"

    try:
        import pycolmap  # type: ignore[import-not-found]

        pycolmap_disponible = True
        pycolmap_cuda = bool(getattr(pycolmap, "has_cuda", False))
    except Exception:  # noqa: BLE001
        pycolmap_disponible = False
        pycolmap_cuda = False

    colmap_exe, colmap_cuda = localizar_colmap_cuda()
    gpu_disponible = consultar_vram_usada_mb() is not None

    print("============================================================")
    print("  AIRGRID ENGINE LAB - HITO 1: ALINEADO SFM DISPERSO")
    print("============================================================")
    print(f"Entrada:        {input_dir} ({fotos_totales} fotos)")
    print(f"Salida:         {output_dir}")
    print(f"GPU detectada:  {gpu_disponible}")
    print(f"Forzar CPU:     {args.forzar_cpu}")

    monitor = MonitorVRAM(intervalo_seg=0.25)
    monitor.start()
    inicio = time.perf_counter()

    motor = "desconocido"
    modo_ejecucion = "cpu"
    fotos_alineadas = 0
    puntos_3d = 0
    estado = "error"
    ply_path: Path | None = None
    motivo_fallback: str | None = None
    error_final: str | None = None

    intento_gpu_realizado = False

    if not args.forzar_cpu and gpu_disponible:
        if pycolmap_disponible and pycolmap_cuda:
            intento_gpu_realizado = True
            motor = "pycolmap_cuda"
            modo_ejecucion = "gpu_cuda"
            try:
                fotos_alineadas, puntos_3d, ply_path = ejecutar_sfm_pycolmap(
                    input_dir, output_dir, usar_gpu=True
                )
                estado = "ok"
            except Exception as exc:  # noqa: BLE001
                motivo_fallback = to_ascii(str(exc))
                print("------------------------------------------------------------")
                print("[AVISO] Fallo la ejecucion GPU CUDA con pycolmap.")
                print(f"[AVISO] Motivo: {motivo_fallback}")
                print("[AVISO] Activando fallback automatico a CPU...")
                print("------------------------------------------------------------")
        elif colmap_exe is not None and colmap_cuda:
            intento_gpu_realizado = True
            motor = "colmap_cli_cuda"
            modo_ejecucion = "gpu_cuda"
            try:
                fotos_alineadas, puntos_3d, ply_path = ejecutar_sfm_colmap_cli(
                    colmap_exe, input_dir, output_dir, usar_gpu=True
                )
                estado = "ok"
            except Exception as exc:  # noqa: BLE001
                motivo_fallback = to_ascii(str(exc))
                print("------------------------------------------------------------")
                print("[AVISO] Fallo la ejecucion GPU CUDA con COLMAP nativo.")
                print(f"[AVISO] Motivo: {motivo_fallback}")
                print("[AVISO] Activando fallback automatico a CPU...")
                print("------------------------------------------------------------")
        else:
            motivo_fallback = "Sin motor CUDA disponible (pycolmap CPU y sin COLMAP CUDA)"
            print(f"[AVISO] {motivo_fallback}. Ejecutando en CPU.")

    if estado != "ok":
        modo_ejecucion = "cpu_fallback" if intento_gpu_realizado else "cpu"
        try:
            if pycolmap_disponible:
                motor = "pycolmap_cpu"
                fotos_alineadas, puntos_3d, ply_path = ejecutar_sfm_pycolmap(
                    input_dir, output_dir, usar_gpu=False
                )
                estado = "ok"
            elif colmap_exe is not None:
                motor = "colmap_cli_cpu"
                fotos_alineadas, puntos_3d, ply_path = ejecutar_sfm_colmap_cli(
                    colmap_exe, input_dir, output_dir, usar_gpu=False
                )
                estado = "ok"
            else:
                raise RuntimeError("No existe ningun motor SfM instalado (pycolmap ni COLMAP).")
        except Exception as exc:  # noqa: BLE001
            error_final = to_ascii(str(exc))
            estado = "error"
            print(f"[ERROR] Fallo el alineado SfM: {error_final}")

    tiempo_seg = round(time.perf_counter() - inicio, 2)
    vram_max_mb = monitor.stop()
    porcentaje_alineadas = (
        round((fotos_alineadas / fotos_totales) * 100.0, 2)
        if fotos_totales > 0
        else 0.0
    )

    metricas: dict[str, Any] = {
        "motor": motor,
        "modo_ejecucion": modo_ejecucion,
        "fotos_totales": fotos_totales,
        "fotos_alineadas": fotos_alineadas,
        "porcentaje_alineadas": porcentaje_alineadas,
        "puntos_3d": puntos_3d,
        "tiempo_seg": tiempo_seg,
        "vram_max_mb": vram_max_mb,
        "estado": estado,
        "fabricante_detectado": meta_camara["fabricante_detectado"],
        "camara_detectada": meta_camara["camara_detectada"],
        "focal_mm": meta_camara["focal_mm"],
        "resolucion_px": meta_camara["resolucion_px"],
        "gps_en_exif": meta_camara["gps_en_exif"],
        "carpeta_entrada": to_ascii(str(input_dir)),
        "archivo_ply": to_ascii(str(ply_path)) if ply_path else None,
        "motivo_fallback": motivo_fallback,
    }
    if error_final:
        metricas["error"] = error_final

    with metricas_path.open("w", encoding="utf-8") as fh:
        json.dump(metricas, fh, indent=2, ensure_ascii=True)
        fh.write("\n")

    print("============================================================")
    print("  RESUMEN METRICAS AIRGRID")
    print("============================================================")
    print(f"Estado:          {estado}")
    print(f"Motor:           {motor}")
    print(f"Modo ejecucion:  {modo_ejecucion}")
    print(
        f"Camara:          {metricas['fabricante_detectado']} "
        f"{metricas['camara_detectada']} ({metricas['focal_mm']} mm, "
        f"{metricas['resolucion_px']}, GPS_EXIF={metricas['gps_en_exif']})"
    )
    print(
        f"Fotos alineadas: {fotos_alineadas} / {fotos_totales} "
        f"({porcentaje_alineadas}%)"
    )
    print(f"Puntos 3D:       {puntos_3d}")
    print(f"Tiempo total:    {tiempo_seg} s")
    print(f"VRAM max:        {vram_max_mb} MB")
    print(f"Nube PLY:        {ply_path}")
    print(f"Metricas JSON:   {metricas_path}")
    print("------------------------------------------------------------")
    print(json.dumps(metricas, indent=2, ensure_ascii=True))
    print("============================================================")

    return 0 if estado == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
