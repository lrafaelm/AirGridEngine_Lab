# AirGrid Engine Lab

Motor fotogrametrico nativo de **AirGrid** para Windows con aceleracion GPU NVIDIA CUDA, sin Docker Desktop, sin WSL2 y sin OpenDroneMap.

Cubre el pipeline completo de extremo a extremo:
**Diagnostico GPU -> SfM + Georreferenciacion UTM (LAS 1.4 + RMSE) -> Nube Densa MVS CUDA (LAS 1.4 / PLY) -> DSM, MDT y Ortomosaico Verdadero (True Ortho GeoTIFF)**, con orquestacion reanudable por checkpoints ante cortes de energia.

## Estructura del Repositorio

```text
AirGridEngine_Lab/
|-- setup_lab.bat                    # Inicializador del entorno aislado Windows (.venv)
|-- ejecutar_airgrid.bat             # Lanzador interactivo del motor completo y reanudacion
|-- subir_github.bat                 # Asistente interactivo de subida a GitHub
|-- requirements.txt                 # Dependencias Python (.venv local)
|-- ESTADO_PROYECTO.md               # Control persistente de estado y recuperacion
|-- src/
|   |-- airgrid_engine.py            # Orquestador maestro reanudable (checkpoint.json)
|   |-- instalar_colmap_cuda.py      # Descarga oficial COLMAP Windows CUDA en bin/colmap/
|   |-- verificar_entorno.py         # Diagnostico GPU NVIDIA, CUDA, pycolmap y COLMAP CLI
|   |-- descargar_dataset_rapido.py  # Descarga y valida micro-dataset publico (18 fotos)
|   |-- preparar_muestra_patron.py   # Copia en solo lectura de bloque central + EXIF/XMP
|   |-- georef_utils.py              # GPS EXIF/XMP -> UTM EPSG, GCPs, RMSE y LAS 1.4
|   |-- hito1_alineado.py            # Hito 1 / 1B: SfM disperso GPU CUDA con fallback CPU
|   |-- hito2_sfm_geo.py             # Hito 2: SfM optimizado (spatial + single_camera) + UTM
|   |-- hito3_mvs_densa.py           # Hito 3: Nube densa MVS GPU CUDA -> PLY + LAS 1.4 UTM
|   |-- hito4_productos_gis.py       # Hito 4: DSM, MDT y True Orthomosaic GeoTIFF + previews
|   `-- tests_humo.py                # Suite de pruebas de humo offline (ASCII, LAS, GeoTIFF)
|-- bin/                             # (ignorado en Git) Binarios nativos Windows (COLMAP CUDA)
|-- datasets/                        # (ignorado en Git) Lotes de prueba locales
|-- salidas/                         # (ignorado en Git) Resultados (.ply, .las, .tif, JSON)
`-- logs/                            # (ignorado en Git) Informes de diagnostico local
```

## Requisitos Previos
- Windows 10/11 x64
- Python 3.12+ en el `PATH`
- GPU NVIDIA con driver actualizado (validado en `NVIDIA GeForce RTX 5060 Ti 16 GB`, CUDA 13.5)

## Instalacion Rapida (desde un clon limpio)

```bat
setup_lab.bat
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe src\instalar_colmap_cuda.py
.venv\Scripts\python.exe src\verificar_entorno.py
.venv\Scripts\python.exe src\tests_humo.py
```

## Uso del Motor Completo (Recomendado para Pruebas)

Puedes usar el lanzador interactivo haciendo doble clic en `ejecutar_airgrid.bat`, o ejecutar directamente el orquestador maestro desde consola:

### Procesado completo (SfM + Georref UTM + MVS Densa + DSM/MDT/Ortofoto)
```bat
.venv\Scripts\python.exe src\airgrid_engine.py --entrada datasets\03_patron_referencia --perfil estandar
```

Perfiles disponibles:
- `rapido`: `OPENCV` + `global_mapper` (GLOMAP GPU), MVS `1600 px` (`window_step=2`, `num_src=8`, fotometrico), DSM/MDT/Ortofoto `15 cm/px` con piramides.
- `estandar`: `OPENCV` + `pose_prior_mapper` (priors UTM cartesianos, elimina efecto domo en Z), MVS `2000 px` (`window_step=2`, `num_src=10`, consistencia geometrica), DSM/MDT/Ortofoto `10 cm/px` con piramides.
- `alta`: `OPENCV` + `pose_prior_mapper`, MVS `3200 px` (`window_step=1`, `num_src=16`, consistencia geometrica), DSM/MDT/Ortofoto `5 cm/px` con piramides.

### Contrato de integracion para la App de AirGrid
`src/airgrid_engine.py` esta preparado para invocarse como subproceso nativo desde AirGrid:
- Emite lineas parseables en tiempo real (sin buffering): `AIRGRID_PROGRESS|<pct>|<etapa>|<mensaje>` (`0` a `100`).
- Persiste en disco de forma atomica `progreso.json`, `checkpoint.json` (reanudable con `--reanudar`) y `metricas_airgrid_completo.json`.
- Todos los GeoTIFF (`dsm_utm.tif`, `mdt_utm.tif`, `ortomosaico_utm.tif`) incluyen compresion LZW, teselado interno y piramides (`overviews [2, 4, 8, 16]`) para carga instantanea.

### Reanudacion ante corte de luz o interrupcion
Cada etapa escribe su progreso de forma atomica en `salidas\<trabajo>\checkpoint.json`. Para retomar exactamente donde se detuvo:
```bat
.venv\Scripts\python.exe src\airgrid_engine.py --reanudar salidas\<CARPETA_TRABAJO>
```

### Validacion opcional con GCPs (CSV)
Formatos soportados: `id,x,y,z` (UTM) o `id,lat,lon,alt` (WGS84):
```bat
.venv\Scripts\python.exe src\airgrid_engine.py --entrada datasets\02_tecnico_gcp --gcps datasets\02_tecnico_gcp\gcps.csv
```

## Ejecucion Modular por Hitos

```bat
:: Hito 1 (micro-dataset publico 18 fotos)
.venv\Scripts\python.exe src\descargar_dataset_rapido.py
.venv\Scripts\python.exe src\hito1_alineado.py

:: Hito 1B (muestra real externa en modo solo lectura)
.venv\Scripts\python.exe src\preparar_muestra_patron.py --origen "<RUTA_FOTOS_BRUTAS>" --cantidad 40
.venv\Scripts\python.exe src\hito1_alineado.py --entrada datasets\03_patron_referencia

:: Hito 2 (SfM optimizado + Georreferenciacion UTM + LAS 1.4 + RMSE)
.venv\Scripts\python.exe src\hito2_sfm_geo.py --entrada datasets\03_patron_referencia

:: Hito 3 (Nube densa MVS en GPU CUDA -> PLY + LAS 1.4 UTM)
.venv\Scripts\python.exe src\hito3_mvs_densa.py

:: Hito 4 (DSM, MDT y Ortomosaico verdadero GeoTIFF)
.venv\Scripts\python.exe src\hito4_productos_gis.py
```

## Benchmarks Validados (RTX 5060 Ti 16 GB, Windows nativo, sin Docker)

| Hito | Producto / Lote | Motor / Modo | Resultado Clave | Tiempo | VRAM max |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **Hito 1** | `brighton_beach` (18 fotos, 4000x2250) | `colmap_cli_cuda` (`gpu_cuda`) | 18/18 (100%), 5,343 pts 3D | 11.23 s | 7,767 MB |
| **Hito 1B** | Muestra real DJI FC6310R (40 fotos, 4864x3648) | `colmap_cli_cuda` (`gpu_cuda`) | 40/40 (100%), 55,164 pts 3D | 81.12 s | 9,129 MB |
| **Hito 2** | SfM optimizado + Georref `EPSG:32719` (40 fotos) | `OPENCV` + `pose_prior_mapper` (UTM cartesiano) | 40/40, 54,116 pts, **`RMSE Z=0.28 m`**, `RMSE 3D=0.55 m` | 108.2 s | 9,486 MB |
| **Hito 2 (rapido)** | SfM global GPU `EPSG:32719` (40 fotos) | `OPENCV` + `global_mapper` (GLOMAP GPU) | 40/40, 53,146 pts, `RMSE XY=0.37 m`, `RMSE Z=1.11 m` | 61.2 s | 9,486 MB |
| **Hito 3** | Nube densa MVS (`2000 px`, `geom_consistency=1`) | `colmap_mvs_cuda` (`gpu_cuda`) | **6,414,141 pts**, `165.74 pts/m2`, `3.87 ha`, `159 MB LAS` | 1116.33 s | 4,507 MB |
| **Hito 4** | DSM + MDT + True Orthomosaic GeoTIFF (`10 cm/px`) | `airgrid_gis_nativo` (`rasterio` + `cv2` + overviews) | `2269x3040 px`, `EPSG:32719`, **100% cobertura** | **12.36 s** | CPU/RAM |
| **E2E Rapido** | Pipeline completo `brighton_beach` (18 fotos) | `airgrid_engine.py --perfil rapido` | `18/18`, `EPSG:32615`, `712k pts` (`182.6 pts/m2`), DSM/MDT/Ortho `100%` | **127.2 s** | 8,240 MB |
| **E2E Estandar v1** | Pipeline completo muestra real (40 fotos, `EPSG:32719`) | `airgrid_engine.py --perfil estandar` | `40/40`, **`RMSE Z=0.38 m`**, **`7.93M pts`** (`174 pts/m2`), MVS 2.3x mas rapido | **643.1 s** | 9,913 MB |
| **Escalado 162** | Vuelo real completo (162 fotos, 4864x3648) | `airgrid_engine.py --perfil rapido --hasta sfm` | **`162/162` (100%)**, `176,132 pts`, `408x408 m`, `RMSE Z=0.60 m` | **310.6 s** | 8,893 MB |
| **Validacion vs ODM** | Contraste pixel a pixel DSM/MDT (4.47M px) + focal fija XMP | `OPENCV` + `ba_refine_focal_length=0` | `std_z = 0.677 m` frente a ODM, sesgo vertical reducido en `16.6 m` | 45.0 s | 8,900 MB |
| **Lote 1 (GCP)** | `Sheffield Cross` (172 fotos `DJI FC300S` + 5 GCPs ODM) | `airgrid_engine.py --perfil rapido` | `172/172` (100%), `EPSG:32617`, `10.33M pts` (`238.7 pts/m2`), `std_gcp=0.17 m` | **14m 15s** | 9,302 MB |
| **Lote 2 (RTK)** | `Miaoli Tuniu-River` (271 fotos `DJI FC6310R` **RTK FIJO**, 24.6 ha) | `airgrid_engine.py --perfil rapido` | `271/271` (100%), `EPSG:32651`, **`RMSE XY=0.11 m`**, `13.95M pts` (`346 MB LAS`) | **22m 01s** | 8,517 MB |
| **Lote 3 (SONY)** | `Waterbury` (248 fotos `SONY DSC-WX220`, 36.7 ha, 1.3 km) | `airgrid_engine.py --perfil estandar` | `231/248` (93.1%), `EPSG:32618`, `16.58M pts` (`411 MB LAS`), Ortho `94.2 MP` `100%` | **51m 46s** | 8,917 MB |

## Estado de Desarrollo
- [x] **Hito 1:** Entorno aislado nativo Windows + verificacion CUDA + SfM disperso basico.
- [x] **Hito 1B:** Seleccion segura en solo lectura + inspeccion EXIF/XMP + SfM sobre vuelo real.
- [x] **Hito 2:** Optimizacion (`spatial_matcher`, `single_camera`) + georreferenciacion UTM (`LAS 1.4` + RMSE).
- [x] **Hito 3:** Nube densa MVS nativa en GPU CUDA (`patch_match_stereo` + `stereo_fusion` + `LAS 1.4` UTM).
- [x] **Hito 4:** Productos GIS nativos (`dsm_utm.tif`, `mdt_utm.tif`, `ortomosaico_utm.tif` + previews PNG).
- [x] **Hito 5:** Orquestador maestro reanudable (`airgrid_engine.py`), soporte GCPs, lanzador Windows (`ejecutar_airgrid.bat`) y suite de tests (`tests_humo.py`).
