@echo off
setlocal enabledelayedexpansion

set "LAB_DIR=C:\AirGridEngine_Lab"

echo ============================================================
echo   AIRGRID ENGINE LAB - Creador de Entorno Aislado (Windows)
echo ============================================================
echo.

if not exist "%LAB_DIR%" (
    mkdir "%LAB_DIR%"
    if errorlevel 1 (
        echo [ERROR] No se pudo crear la carpeta %LAB_DIR%.
        pause
        exit /b 1
    )
)

cd /d "%LAB_DIR%"

for %%D in (bin datasets datasets\01_rapido_20fotos datasets\02_tecnico_gcp datasets\03_patron_referencia src salidas logs) do (
    if not exist "%%D" mkdir "%%D"
)

echo [1/4] Comprobando herramientas del sistema...
python --version
if errorlevel 1 (
    echo [ERROR] Python no encontrado en el PATH.
    pause
    exit /b 1
)

git --version
if errorlevel 1 (
    echo [AVISO] Git no encontrado en el PATH. Se omitira la inicializacion del repositorio.
) else (
    if not exist ".git" git init
)

echo.
echo [2/4] Comprobando GPU NVIDIA y soporte CUDA...
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
if errorlevel 1 (
    echo [AVISO] No se detecto nvidia-smi. El laboratorio funcionara en modo CPU hasta revisar drivers.
)

echo.
echo [3/4] Creando entorno virtual aislado (.venv)...
if not exist ".venv" (
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Fallo al crear el entorno virtual .venv.
        pause
        exit /b 1
    )
)

call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip

echo.
echo [4/4] Generando .gitignore y README_LAB.md en ASCII puro...
(
echo .venv/
echo __pycache__/
echo *.pyc
echo bin/
echo datasets/
echo salidas/
echo logs/
) > .gitignore

if not exist "README_LAB.md" (
    (
    echo # AirGrid Engine Lab
    echo.
    echo Laboratorio independiente para el motor fotogrametrico nativo de AirGrid ^(sin Docker ni ODM^).
    echo.
    echo ## Estructura
    echo - `bin/`: Binarios nativos Windows ^(COLMAP CUDA, AliceVision, PDAL/GDAL^).
    echo - `datasets/`: Lotes de prueba fijos ^(rapido, tecnico con GCPs y patron de referencia^).
    echo - `src/`: Orquestador en Python y scripts de validacion.
    echo - `salidas/`: Resultados y `metricas_airgrid.json` por ejecucion.
    ) > README_LAB.md
)

echo.
echo ============================================================
echo   ENTORNO LISTO EN: %LAB_DIR%
echo   Siguiente paso: Abre Google Antigravity en %LAB_DIR%
echo ============================================================
pause
