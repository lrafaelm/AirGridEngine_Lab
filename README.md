# AirGrid Engine Lab

Laboratorio independiente en Windows para el motor fotogrametrico nativo de **AirGrid** con aceleracion GPU NVIDIA CUDA, sin Docker Desktop, sin WSL2 y sin OpenDroneMap.

## Objetivos
- Construir y validar un pipeline fotogrametrico reproducible en Windows nativo (`Python 3.12` + `COLMAP CUDA` + `pycolmap` + `pyproj` + `laspy`).
- Reportar metricas neutras en formato JSON (`metricas_airgrid.json`) por cada ejecucion: motor, modo GPU/CPU, alineado, puntos 3D, tiempos por etapa, pico de VRAM y precision geometrica (RMSE X/Y/Z).
- Mantener el codigo, logs y manifiestos en **ASCII puro (UTF-8)** y rutas dinamicas relativas al repositorio.

## Estructura del Repositorio

```text
AirGridEngine_Lab/
|-- setup_lab.bat                    # Inicializador del entorno aislado Windows
|-- requirements.txt                 # Dependencias Python (.venv local)
|-- src/
|   |-- instalar_colmap_cuda.py      # Descarga oficial COLMAP Windows CUDA en bin/colmap/
|   |-- verificar_entorno.py         # Diagnostico GPU NVIDIA, CUDA, pycolmap y COLMAP CLI
|   |-- descargar_dataset_rapido.py  # Descarga y valida micro-dataset publico (18 fotos)
|   |-- preparar_muestra_patron.py   # Copia en modo solo lectura de bloque central + EXIF/XMP
|   |-- georef_utils.py              # GPS EXIF/XMP -> UTM EPSG, RMSE y exportacion LAS 1.4
|   |-- hito1_alineado.py            # Hito 1 / 1B: SfM disperso GPU CUDA con fallback CPU
|   `-- hito2_sfm_geo.py             # Hito 2: SfM optimizado (spatial + single_camera) + UTM
|-- bin/                             # (ignorado en Git) Binarios nativos Windows (COLMAP CUDA)
|-- datasets/                        # (ignorado en Git) Lotes de prueba locales
|-- salidas/                         # (ignorado en Git) Resultados (.ply, .las, metricas)
`-- logs/                            # (ignorado en Git) Informes de diagnostico local
```

## Requisitos Previos
- Windows 10/11 x64
- Python 3.12+ en el `PATH`
- GPU NVIDIA con driver actualizado (validado en `NVIDIA GeForce RTX 5060 Ti 16 GB`, CUDA 13.5; funciona tambien con fallback automatico a CPU si no hay GPU compatible)

## Instalacion Rapida (desde un clon limpio)

1. Crear carpetas locales y entorno virtual `.venv`:
   ```bat
   setup_lab.bat
   ```
2. Instalar dependencias Python en `.venv`:
   ```bat
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
3. Instalar el binario oficial `COLMAP 4.2.1 CUDA` para Windows en `bin\colmap\`:
   ```bat
   .venv\Scripts\python.exe src\instalar_colmap_cuda.py
   ```
4. Verificar GPU, CUDA y motores disponibles:
   ```bat
   .venv\Scripts\python.exe src\verificar_entorno.py
   ```

## Flujo de Ejecucion por Hitos

### Hito 1 - Micro-dataset publico y SfM disperso en GPU CUDA
```bat
.venv\Scripts\python.exe src\descargar_dataset_rapido.py
.venv\Scripts\python.exe src\hito1_alineado.py
```

### Hito 1B - Muestra real externa (solo lectura) y autocalibracion
Copia de forma segura un bloque consecutivo central (30-50 fotos) sin modificar el origen y extrae automaticamente camara/EXIF/XMP en `manifiesto_muestra.json`:
```bat
.venv\Scripts\python.exe src\preparar_muestra_patron.py --origen "<RUTA_FOTOS_BRUTAS>" --cantidad 40
.venv\Scripts\python.exe src\hito1_alineado.py --entrada datasets\03_patron_referencia
```

### Hito 2 - SfM optimizado y Georreferenciacion Metrica UTM (LAS 1.4 + RMSE)
Ejecuta `single_camera` + `spatial_matcher` en GPU CUDA, georreferencia con `colmap model_aligner` al huso UTM detectado automaticamente y exporta `nube_dispersa_utm.las` (con CRS embebido), `nube_dispersa_local_utm.ply`, `residuos_camaras.csv` y `metricas_airgrid.json`:
```bat
.venv\Scripts\python.exe src\hito2_sfm_geo.py --entrada datasets\03_patron_referencia
```

## Resultados Validados de Referencia (RTX 5060 Ti 16 GB, Windows nativo)

| Hito | Dataset | Motor / Modo | Alineadas | Puntos 3D | Tiempo | VRAM max | Notas |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Hito 1** | `brighton_beach` (18 fotos, 4000x2250) | `colmap_cli_cuda` (`gpu_cuda`) | 18/18 (100%) | 5,343 | 11.23 s | 7,767 MB | `exhaustive_matcher` |
| **Hito 1B** | Muestra real DJI FC6310R (40 fotos, 4864x3648) | `colmap_cli_cuda` (`gpu_cuda`) | 40/40 (100%) | 55,164 | 81.12 s | 9,129 MB | `exhaustive_matcher` |
| **Hito 2** | Muestra real DJI FC6310R (40 fotos, 4864x3648) | `colmap_cli_cuda` (`gpu_cuda`) | 40/40 (100%) | 55,985 | 94.00 s | 9,486 MB | `spatial` + `single_camera` + UTM (`RMSE XY=0.27 m`) |

## Hoja de Ruta
- [x] **Hito 1:** Entorno aislado nativo Windows + verificacion CUDA + SfM disperso basico.
- [x] **Hito 1B:** Seleccion segura en solo lectura + inspeccion EXIF/XMP + SfM sobre vuelo real.
- [x] **Hito 2:** Optimizacion (`spatial_matcher`, `single_camera`) + georreferenciacion UTM (`LAS 1.4` + RMSE).
- [ ] **Hito 2B:** Evaluacion de `pose_prior_mapper` / `global_mapper` y soporte de GCPs.
- [ ] **Hito 3:** Nube densa MVS nativa en GPU CUDA (`patch_match_stereo` + `stereo_fusion`).
- [ ] **Hito 4:** Clasificacion de terreno, DSM/MDT GeoTIFF y ortomosaico nativo.
