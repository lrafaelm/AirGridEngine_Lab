# Estado del Proyecto - AirGrid Engine Lab

Archivo de control persistente para retomar el trabajo tras un corte de energia, reinicio o perdida de internet.

## Estado Actual: PROGRAMACION COMPLETA Y LISTA PARA PRUEBAS

Todos los hitos del motor fotogrametrico nativo (sin Docker ni ODM) han sido programados, ejecutados y validados de extremo a extremo sobre 40 fotos reales (`DJI FC6310R`, `4864x3648`):

- [x] **Hito 1:** Entorno aislado `.venv`, `COLMAP 4.2.1 CUDA` nativo, diagnostico GPU (`src/verificar_entorno.py`) y SfM disperso (`18/18`, `11.23 s`).
- [x] **Hito 1B:** Seleccion segura en solo lectura + manifiesto EXIF/XMP (`src/preparar_muestra_patron.py`) y SfM disperso sobre 40 fotos reales (`40/40`, `55,164` pts, `81.12 s`).
- [x] **Hito 2:** SfM optimizado (`single_camera` + `spatial_matcher`) + georreferenciacion UTM `EPSG:32719` + `LAS 1.4` + RMSE (`src/hito2_sfm_geo.py`, `XY=0.2684 m`, `55,985` pts, `94.0 s`).
- [x] **Hito 3:** Nube densa MVS nativa en GPU CUDA (`src/hito3_mvs_densa.py`, **6,414,141 pts**, `165.74 pts/m2`, `38,701 m2`, `159.04 MB` en `nube_densa_utm.las`, `4,507 MB` VRAM, `1116.33 s`).
- [x] **Hito 4:** Productos GIS nativos (`src/hito4_productos_gis.py`, **12.36 s** total): `dsm_utm.tif` (`9.64 MB`), `mdt_utm.tif` (`11.62 MB`, terreno `99.1%`) y `ortomosaico_utm.tif` (`12.14 MB`, `2269x3040 px`, `100%` cobertura en `EPSG:32719`) + vistas previas PNG.
- [x] **Hito 5:** Orquestador maestro reanudable con `checkpoint.json` atomico + soporte GCPs (`src/airgrid_engine.py`), lanzador Windows (`ejecutar_airgrid.bat`) y suite de pruebas offline (`src/tests_humo.py`).

## Ultimas Salidas Locales Validadas (para inspeccion en CloudCompare / QGIS)
- **Nube dispersa UTM (`LAS 1.4`):** `salidas/hito2_geo_20261202_111927/nube_dispersa_utm.las`
- **Nube densa UTM (`LAS 1.4`, 6.41M pts):** `salidas/hito3_mvs_20261202_113249/nube_densa_utm.las`
- **DSM GeoTIFF (`10 cm/px`):** `salidas/hito4_gis_20261202_115202/dsm_utm.tif`
- **MDT GeoTIFF (`10 cm/px`):** `salidas/hito4_gis_20261202_115202/mdt_utm.tif`
- **Ortomosaico GeoTIFF (`10 cm/px`):** `salidas/hito4_gis_20261202_115202/ortomosaico_utm.tif`

## Como continuar o empezar las pruebas tras reinicio / corte de red
1. Doble clic en `ejecutar_airgrid.bat` para lanzar un nuevo procesado, reanudar uno interrumpido o correr `tests_humo.py`.
2. Para probar el vuelo completo o cualquier otro lote desde consola:
   ```bat
   .venv\Scripts\python.exe src\airgrid_engine.py --entrada <CARPETA_FOTOS> --perfil estandar
   ```
3. Si una ejecucion se interrumpe por corte de energia, retomarla exactamente en la etapa pendiente:
   ```bat
   .venv\Scripts\python.exe src\airgrid_engine.py --reanudar salidas\<CARPETA_TRABAJO>
   ```
4. Para sincronizar cambios futuros con GitHub (si hubo desconexion de red):
   ```bat
   subir_github.bat
   ```
