"""Diagnostico nativo de entorno para AirGrid Engine Lab (Windows, sin Docker)."""

from __future__ import annotations

import json
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parent.parent
BIN_COLMAP_DIR = ROOT_DIR / "bin" / "colmap"
LOGS_DIR = ROOT_DIR / "logs"
OUTPUT_JSON = LOGS_DIR / "entorno_info.json"


def to_ascii(text: str) -> str:
    """Convierte texto arbitrario a ASCII puro seguro."""
    return text.encode("ascii", errors="ignore").decode("ascii").strip()


def run_cmd(cmd: list[str], timeout: int = 15) -> tuple[int, str, str]:
    """Ejecuta un comando sin consola interactiva y devuelve codigo, stdout y stderr."""
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout, proc.stderr
    except FileNotFoundError:
        return 127, "", "Command not found"
    except Exception as exc:  # noqa: BLE001
        return 1, "", to_ascii(str(exc))


def detectar_gpu_nvidia() -> dict[str, Any]:
    """Consulta nvidia-smi para obtener modelo GPU, VRAM, driver y CUDA."""
    info: dict[str, Any] = {
        "disponible": False,
        "gpu_modelo": None,
        "vram_total_mb": None,
        "vram_libre_mb": None,
        "driver_version": None,
        "cuda_version": None,
        "error": None,
    }

    rc, out, err = run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.free,driver_version",
            "--format=csv,noheader,nounits",
        ]
    )
    if rc != 0 or not out.strip():
        info["error"] = to_ascii(err or out or "nvidia-smi no disponible")
        return info

    first_line = out.strip().splitlines()[0]
    parts = [p.strip() for p in first_line.split(",")]
    if len(parts) >= 4:
        info["disponible"] = True
        info["gpu_modelo"] = to_ascii(parts[0])
        try:
            info["vram_total_mb"] = int(float(parts[1]))
        except ValueError:
            info["vram_total_mb"] = None
        try:
            info["vram_libre_mb"] = int(float(parts[2]))
        except ValueError:
            info["vram_libre_mb"] = None
        info["driver_version"] = to_ascii(parts[3])

    rc_full, out_full, _ = run_cmd(["nvidia-smi"])
    if rc_full == 0 and out_full:
        match = re.search(r"CUDA(?:\s+UMD)?\s+Version:\s*([0-9.]+)", out_full)
        if match:
            info["cuda_version"] = to_ascii(match.group(1))

    return info


def detectar_pycolmap() -> dict[str, Any]:
    """Comprueba la instalacion de pycolmap y si tiene soporte CUDA."""
    info: dict[str, Any] = {
        "instalado": False,
        "version": None,
        "soporte_cuda": False,
        "error": None,
    }
    try:
        import pycolmap  # type: ignore[import-not-found]

        info["instalado"] = True
        info["version"] = to_ascii(str(getattr(pycolmap, "__version__", "unknown")))
        info["soporte_cuda"] = bool(getattr(pycolmap, "has_cuda", False))
    except Exception as exc:  # noqa: BLE001
        info["error"] = to_ascii(str(exc))
    return info


def localizar_colmap_cli() -> Path | None:
    """Busca el ejecutable nativo de COLMAP dentro de bin/colmap."""
    candidatos = [
        BIN_COLMAP_DIR / "bin" / "colmap.exe",
        BIN_COLMAP_DIR / "colmap.exe",
        BIN_COLMAP_DIR / "COLMAP.bat",
    ]
    for ruta in candidatos:
        if ruta.is_file():
            return ruta
    return None


def detectar_colmap_binario() -> dict[str, Any]:
    """Verifica el binario COLMAP en bin/colmap y su soporte CUDA."""
    info: dict[str, Any] = {
        "encontrado": False,
        "ruta": None,
        "version_linea": None,
        "soporte_cuda": False,
        "error": None,
    }
    exe_path = localizar_colmap_cli()
    if exe_path is None:
        info["error"] = "No se encontro binario COLMAP en bin/colmap"
        return info

    info["encontrado"] = True
    info["ruta"] = to_ascii(str(exe_path))

    cmd = [str(exe_path), "-h"]
    if exe_path.suffix.lower() == ".bat":
        cmd = ["cmd", "/c", str(exe_path), "-h"]

    rc, out, err = run_cmd(cmd, timeout=20)
    combined = (out + "\n" + err).strip()
    if rc != 0 and "COLMAP" not in combined:
        info["error"] = to_ascii(combined[:300] or f"Exit code {rc}")
        return info

    for line in combined.splitlines():
        if "COLMAP" in line:
            clean_line = to_ascii(line)
            info["version_linea"] = clean_line
            if "with cuda" in clean_line.lower():
                info["soporte_cuda"] = True
            break

    return info


def elegir_motor_recomendado(
    gpu: dict[str, Any],
    pycolmap_info: dict[str, Any],
    colmap_bin: dict[str, Any],
) -> str:
    """Selecciona el motor recomendado segun GPU y soporte CUDA disponible."""
    gpu_ok = bool(gpu.get("disponible"))
    if gpu_ok and pycolmap_info.get("instalado") and pycolmap_info.get("soporte_cuda"):
        return "pycolmap_cuda"
    if gpu_ok and colmap_bin.get("encontrado") and colmap_bin.get("soporte_cuda"):
        return "colmap_cli_cuda"
    if pycolmap_info.get("instalado"):
        return "pycolmap_cpu"
    if colmap_bin.get("encontrado"):
        return "colmap_cli_cpu"
    return "ninguno"


def main() -> int:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    gpu = detectar_gpu_nvidia()
    pycolmap_info = detectar_pycolmap()
    colmap_bin = detectar_colmap_binario()
    motor_recomendado = elegir_motor_recomendado(gpu, pycolmap_info, colmap_bin)

    reporte: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "lab_dir": to_ascii(str(ROOT_DIR)),
        "sistema": {
            "os": to_ascii(platform.system()),
            "release": to_ascii(platform.release()),
            "arquitectura": to_ascii(platform.machine()),
            "python_version": to_ascii(platform.python_version()),
            "python_executable": to_ascii(sys.executable),
        },
        "gpu_nvidia": gpu,
        "pycolmap": pycolmap_info,
        "colmap_binario": colmap_bin,
        "motor_recomendado": motor_recomendado,
    }

    with OUTPUT_JSON.open("w", encoding="utf-8") as fh:
        json.dump(reporte, fh, indent=2, ensure_ascii=True)
        fh.write("\n")

    print("============================================================")
    print("  AIRGRID ENGINE LAB - DIAGNOSTICO DE ENTORNO")
    print("============================================================")
    print(f"Python:            {reporte['sistema']['python_version']}")
    if gpu["disponible"]:
        print(
            f"GPU NVIDIA:        {gpu['gpu_modelo']} "
            f"({gpu['vram_total_mb']} MB VRAM, driver {gpu['driver_version']}, "
            f"CUDA {gpu['cuda_version']})"
        )
    else:
        print(f"GPU NVIDIA:        NO DETECTADA ({gpu['error']})")

    if pycolmap_info["instalado"]:
        print(
            f"pycolmap:          {pycolmap_info['version']} "
            f"(CUDA={pycolmap_info['soporte_cuda']})"
        )
    else:
        print(f"pycolmap:          NO INSTALADO ({pycolmap_info['error']})")

    if colmap_bin["encontrado"]:
        print(
            f"COLMAP binario:    {colmap_bin['version_linea']} "
            f"(CUDA={colmap_bin['soporte_cuda']})"
        )
    else:
        print(f"COLMAP binario:    NO ENCONTRADO ({colmap_bin['error']})")

    print(f"Motor recomendado: {motor_recomendado}")
    print(f"Informe guardado:  {OUTPUT_JSON}")
    print("============================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
