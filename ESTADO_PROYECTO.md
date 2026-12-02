# Estado del Proyecto - AirGrid Engine Lab

Archivo de control persistente para retomar el trabajo o integrar el motor en la app de AirGrid.

## Estado Actual: MOTOR LISTO PARA INTEGRAR EN LA APP DE AIRGRID (v1.0)

Todos los hitos del motor fotogrametrico nativo (sin Docker ni ODM), incluidas las mejoras de precision en Z, aceleracion SfM/MVS y contrato de progreso para UI, estan completos, validados y subidos a GitHub:

- [x] **Hito 1 y 1B:** Entorno aislado `.venv`, `COLMAP 4.2.1 CUDA` nativo, diagnostico GPU y seleccion segura en solo lectura + manifiesto EXIF/XMP.
- [x] **Hito 2 (Mejorado):** Modelo `OPENCV` (con calibracion XMP automatica) + `pose_prior_mapper` con priors UTM cartesianos (`RMSE Z` reducido de `3.84 m` a **`0.278 m`** en 40 fotos reales) y opcion `global_mapper` (GLOMAP GPU, -39% tiempo).
- [x] **Hito 3 (Acelerado):** Nube densa MVS nativa en GPU CUDA (`window_step`, `num_iterations`, `num_src_images` por perfil) + exportador vectorizado `LAS 1.4` con CRS embebido.
- [x] **Hito 4 (Optimizado GIS):** `dsm_utm.tif`, `mdt_utm.tif` y `ortomosaico_utm.tif` con compresion LZW, teselado y piramides internas (`overviews [2, 4, 8, 16]`) + previews PNG.
- [x] **Hito 5 (Contrato App AirGrid):** Orquestador maestro reanudable `src/airgrid_engine.py` con `AIRGRID_PROGRESS|<pct>|<etapa>|<mensaje>`, `progreso.json` y `checkpoint.json` atomicos, soporte GCPs CSV, lanzador `ejecutar_airgrid.bat` y `tests_humo.py` (`20/20 PASS`).
- [x] **Prueba End-to-End completa validada:** `airgrid_engine.py --entrada datasets\01_rapido_20fotos --perfil rapido` completado de principio a fin en **`127.2 s`** (`18/18`, `EPSG:32615`, `712,242 pts`, `182.58 pts/m2`, DSM/MDT/Ortofoto con piramides `[2, 4, 8, 16]` y `--reanudar` verificado).

## Ultimas Salidas Locales Validadas
- **Muestra real 40 fotos (DJI FC6310R, `EPSG:32719`):**
  - `salidas/hito3_mvs_20261202_113249/nube_densa_utm.las` (6.41M pts, `165.74 pts/m2`)
  - `salidas/hito4_gis_20261202_115202/dsm_utm.tif`, `mdt_utm.tif`, `ortomosaico_utm.tif`
- **Pipeline End-to-End completo (`brighton_beach`, `EPSG:32615`):**
  - `salidas/test_e2e_brighton/metricas_airgrid_completo.json`
  - `salidas/test_e2e_brighton/02_mvs/nube_densa_utm.las`
  - `salidas/test_e2e_brighton/03_gis/ortomosaico_utm.tif`

## Siguiente Paso: Integracion en la App de AirGrid
Invocar desde AirGrid como subproceso nativo:
```bat
C:\AirGridEngine_Lab\.venv\Scripts\python.exe C:\AirGridEngine_Lab\src\airgrid_engine.py --entrada "<CARPETA_FOTOS>" --perfil estandar --trabajo "<ID_PROYECTO>"
```
Leyendo `AIRGRID_PROGRESS|<pct>|<etapa>|<mensaje>` en stdout (o `progreso.json`) y al terminar `metricas_airgrid_completo.json`.
