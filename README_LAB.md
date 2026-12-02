# AirGrid Engine Lab

Laboratorio independiente para el motor fotogrametrico nativo de AirGrid (sin Docker ni ODM).

## Estructura
- `bin/`: Binarios nativos Windows (COLMAP CUDA, AliceVision, PDAL/GDAL).
- `datasets/`: Lotes de prueba fijos (rapido, tecnico con GCPs y patron de referencia).
- `src/`: Orquestador en Python y scripts de validacion.
- `salidas/`: Resultados y `metricas_airgrid.json` por ejecucion.
