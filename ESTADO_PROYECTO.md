# Estado del Proyecto - AirGrid Engine Lab

Archivo de control persistente para retomar el trabajo en caso de corte de energia o perdida de internet.

## Estado por Hitos
- [x] **Hito 1:** Entorno aislado `.venv`, `COLMAP 4.2.1 CUDA` nativo, diagnostico GPU y SfM disperso (`brighton_beach`, 18/18 fotos, 11.23 s).
- [x] **Hito 1B:** Seleccion segura en solo lectura + manifiesto EXIF/XMP + SfM disperso sobre muestra real DJI FC6310R (40/40 fotos, 55,164 pts, 81.12 s).
- [x] **Hito 2:** SfM optimizado (`single_camera` + `spatial_matcher`) + georreferenciacion UTM (`EPSG:32719`) + exportacion `LAS 1.4` + RMSE (`XY=0.2684 m`, 55,985 pts, 94.0 s).
- [~] **Hito 3:** Nube densa MVS nativa en GPU CUDA (`src/hito3_mvs_densa.py`) -> ejecutandose sobre 40 fotos.
- [ ] **Hito 4:** Generador de productos GIS nativos (`src/hito4_productos_gis.py`: DSM, MDT y Ortomosaico GeoTIFF).
- [ ] **Hito 5:** Orquestador maestro reanudable con checkpoints + soporte GCPs (`src/airgrid_engine.py`, `ejecutar_airgrid.bat`) y suite de pruebas (`src/tests_humo.py`).

## Como retomar tras un reinicio o corte de red
1. Abrir terminal en `C:\AirGridEngine_Lab`.
2. Verificar estado local:
   ```bat
   git status
   .venv\Scripts\python.exe src\verificar_entorno.py
   ```
3. Si hubo commits locales sin subir por falta de internet:
   ```bat
   git push origin main
   ```
4. Para reanudar una ejecucion interrumpida del motor maestro:
   ```bat
   .venv\Scripts\python.exe src\airgrid_engine.py --reanudar salidas\<CARPETA_EJECUCION>
   ```
