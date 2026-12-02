@echo off
setlocal enabledelayedexpansion

cd /d "%~dp0"

echo ============================================================
echo   AIRGRID ENGINE LAB - Lanzador de Pipeline Fotogrametrico
echo ============================================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] No existe .venv. Ejecuta primero setup_lab.bat.
    pause
    exit /b 1
)

echo Selecciona una opcion:
echo   [1] Nuevo procesado completo (SfM + Georref UTM + MVS + DSM/MDT/Ortofoto)
echo   [2] Reanudar un trabajo interrumpido desde checkpoint.json
echo   [3] Ejecutar diagnostico de entorno GPU/CUDA
echo   [4] Ejecutar suite de pruebas rapidas (tests_humo.py)
echo.
set "OPCION="
set /p "OPCION=Opcion (1-4): "

if "!OPCION!"=="1" goto :nuevo
if "!OPCION!"=="2" goto :reanudar
if "!OPCION!"=="3" goto :diagnostico
if "!OPCION!"=="4" goto :tests
echo [ERROR] Opcion no valida.
pause
exit /b 1

:nuevo
echo.
set "ENTRADA="
set /p "ENTRADA=Carpeta de fotos (Enter para datasets\03_patron_referencia): "
if "!ENTRADA!"=="" set "ENTRADA=datasets\03_patron_referencia"

set "PERFIL="
set /p "PERFIL=Perfil [rapido / estandar / alta] (Enter para estandar): "
if "!PERFIL!"=="" set "PERFIL=estandar"

set "GCPS="
set /p "GCPS=Archivo CSV de GCPs opcional (Enter para omitir): "

if "!GCPS!"=="" (
    ".venv\Scripts\python.exe" src\airgrid_engine.py --entrada "!ENTRADA!" --perfil "!PERFIL!"
) else (
    ".venv\Scripts\python.exe" src\airgrid_engine.py --entrada "!ENTRADA!" --perfil "!PERFIL!" --gcps "!GCPS!"
)
pause
exit /b %errorlevel%

:reanudar
echo.
echo Trabajos con checkpoint disponibles en salidas\:
for /d %%D in (salidas\*) do (
    if exist "%%D\checkpoint.json" echo   - %%D
)
echo.
set "RUN_DIR="
set /p "RUN_DIR=Pega la ruta de la carpeta a reanudar (ej. salidas\airgrid_run_...): "
if "!RUN_DIR!"=="" (
    echo [ERROR] Ruta vacia.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" src\airgrid_engine.py --reanudar "!RUN_DIR!"
pause
exit /b %errorlevel%

:diagnostico
".venv\Scripts\python.exe" src\verificar_entorno.py
pause
exit /b %errorlevel%

:tests
".venv\Scripts\python.exe" src\tests_humo.py
pause
exit /b %errorlevel%
