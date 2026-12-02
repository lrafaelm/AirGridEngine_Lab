# Estado del Proyecto - AirGrid Engine Lab

Archivo de control persistente para retomar el trabajo o integrar el motor en la app de AirGrid.

## Estado Actual: BATERIA DE PRUEBAS SUPERADA - LISTO PARA INTEGRAR EN AIRGRID (v1.1)

Todos los hitos del motor fotogrametrico nativo (sin Docker ni ODM) y la bateria completa de pruebas pre-integracion han sido validados y subidos a GitHub:

### Bateria de Pruebas Pre-Integracion (Superada)
1. **Prueba 1 (Errores y recuperacion):** Carpeta vacia/invalida -> `rc=1`, `checkpoint.json` marca `sfm_geo=failed`, `progreso.json` marca `estado_global="interrumpido"`, `--reanudar` verificado sin reprocesar etapas ya completas.
2. **Prueba 2 (40 fotos reales en perfil `estandar` v1.0):**
   - `40/40` (`100%`), `RMSE Z = 0.3756 m` (vs `3.84 m` inicial), `RMSE 3D = 0.568 m`.
   - MVS GPU acelerado: **`461.0 s`** (2.34x mas rapido que los `1079 s` iniciales), generando **`7,935,201` puntos** (`174.01 pts/m2`, `4.56 ha`, `196.76 MB LAS`).
   - GIS (`dsm_utm.tif`, `mdt_utm.tif`, `ortomosaico_utm.tif` con piramides `[2, 4, 8, 16]`): **`16.59 s`**, `100%` cobertura.
   - Tiempo total end-to-end: **`10 min 43 s`** (`643.1 s`).
3. **Prueba 3 (Escalado vuelo real completo - 162 fotos `4864x3648`):**
   - **`162/162` (`100%`)** alineadas con `OPENCV + spatial + global_mapper`, `176,132` pts dispersos, `408 m x 408 m`, `RMSE XY = 0.48 m`, `RMSE Z = 0.60 m`, `VRAM max = 8.9 GB` en **`5 min 10 s`**.
4. **Prueba 4 (Comparativa cuantitativa contra ODM en solo lectura + Fix de focal XMP):**
   - Detectado sesgo de escala vertical (`-21.2 m`) cuando `ba_refine_focal_length=1` dejaba derivar la focal en vuelos 100% nadir.
   - Corregido en `src/hito2_sfm_geo.py` (`--refinar-focal auto` fija la focal cuando existe `CalibratedFocalLength` en XMP): eliminados **`16.6 m`** de sesgo y **`std_z = 0.677 m`** frente al DSM de referencia de ODM.
5. **Suite automatizada `src/tests_humo.py`:** `20/20` archivos `PASS` (sintaxis, ASCII puro, UTM, LAS 1.4, DSM/MDT/GCP, checkpoint).
6. **Validacion multi-sensor sobre 3 lotes externos (691 fotos totales, 0 fallos):**
   - **Lote 1 (`Sheffield Cross`, 172 fotos `DJI FC300S` + `gcp_file.txt`, `rapido`):** `172/172` (100%), `EPSG:32617`, `10.33M pts` (`238.7 pts/m2`), consistencia interna en los 5 GCPs de `0.17 m`, tiempo total `14m 15s`.
   - **Lote 2 (`Miaoli Tuniu-River`, 271 fotos `DJI FC6310R` RTK FIJO, 24.6 ha, `rapido`):** `271/271` (100%), `EPSG:32651`, **`RMSE XY = 0.1115 m`**, `RMSE Z = 0.285 m`, `13.95M pts`, tiempo total `22m 01s`.
   - **Lote 3 (`Waterbury`, 248 fotos `SONY DSC-WX220` no-DJI, 36.7 ha, `estandar`):** `231/248` (93.15%), `EPSG:32618`, `RMSE Z = 0.60 m`, `16.58M pts` (`411 MB LAS`), Ortomosaico `7205x13076 px` (`100%` cobertura con `binary_fill_holes` y piramides), tiempo total `51m 46s`.

## Contrato de Integracion en la App de AirGrid
```bat
C:\AirGridEngine_Lab\.venv\Scripts\python.exe C:\AirGridEngine_Lab\src\airgrid_engine.py --entrada "<CARPETA_FOTOS>" --perfil estandar --trabajo "<ID_PROYECTO>"
```
- **Progreso en vivo:** leer `AIRGRID_PROGRESS|<pct>|<etapa>|<mensaje>` en stdout o `salidas\<ID_PROYECTO>\progreso.json`.
- **Reanudacion tras corte de energia:** `--reanudar "salidas\<ID_PROYECTO>"`.
- **Entregables consolidados:** `salidas\<ID_PROYECTO>\metricas_airgrid_completo.json`.
