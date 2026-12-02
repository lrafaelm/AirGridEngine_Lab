@echo off
setlocal enabledelayedexpansion

cd /d "%~dp0"

echo ============================================================
echo   AIRGRID ENGINE LAB - Asistente de subida a GitHub
echo ============================================================
echo.

git --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Git no esta instalado o no se encuentra en el PATH.
    pause
    exit /b 1
)

if not exist ".git" (
    echo [ERROR] Esta carpeta no es un repositorio Git inicializado.
    pause
    exit /b 1
)

echo [1/4] Verificando identidad Git...
for /f "delims=" %%A in ('git config user.name 2^>nul') do set "GIT_NAME=%%A"
for /f "delims=" %%A in ('git config user.email 2^>nul') do set "GIT_EMAIL=%%A"
echo   Nombre actual: !GIT_NAME!
echo   Email actual:  !GIT_EMAIL!
echo.
set "NEW_EMAIL="
set /p "NEW_EMAIL=Si deseas cambiar el email para GitHub escribelo aqui (Enter para mantener): "
if not "!NEW_EMAIL!"=="" (
    git config user.email "!NEW_EMAIL!"
    set "GIT_EMAIL=!NEW_EMAIL!"
    echo   [OK] Email actualizado localmente a: !GIT_EMAIL!
    set "AMEND_ANS="
    set /p "AMEND_ANS=Actualizar tambien el autor del ultimo commit? (s/N): "
    if /i "!AMEND_ANS!"=="s" (
        git commit --amend --reset-author --no-edit
    )
)

echo.
echo [2/4] Verificando remoto 'origin'...
set "CURRENT_ORIGIN="
for /f "delims=" %%A in ('git remote get-url origin 2^>nul') do set "CURRENT_ORIGIN=%%A"

if "!CURRENT_ORIGIN!"=="" (
    echo   No hay ningun remoto 'origin' configurado.
    echo   Ejemplo: https://github.com/TU_USUARIO/AirGridEngine_Lab.git
    set "REPO_URL="
    set /p "REPO_URL=Pega la URL del repositorio en GitHub: "
    if "!REPO_URL!"=="" (
        echo [ERROR] No se ingreso ninguna URL. Operacion cancelada.
        pause
        exit /b 1
    )
    git remote add origin "!REPO_URL!"
    if errorlevel 1 (
        echo [ERROR] No se pudo agregar el remoto 'origin'.
        pause
        exit /b 1
    )
    echo   [OK] Remoto agregado: !REPO_URL!
) else (
    echo   Remoto actual: !CURRENT_ORIGIN!
    set "NEW_URL="
    set /p "NEW_URL=Pega una nueva URL para cambiarlo (Enter para mantener): "
    if not "!NEW_URL!"=="" (
        git remote set-url origin "!NEW_URL!"
        echo   [OK] Remoto actualizado a: !NEW_URL!
    )
)

echo.
echo [3/4] Comprobando cambios pendientes...
set "HAS_CHANGES="
for /f "delims=" %%A in ('git status --porcelain') do set "HAS_CHANGES=1"

if defined HAS_CHANGES (
    git status --short
    echo.
    set "COMMIT_MSG="
    set /p "COMMIT_MSG=Mensaje de commit (Enter para 'chore: update AirGrid Engine Lab'): "
    if "!COMMIT_MSG!"=="" set "COMMIT_MSG=chore: update AirGrid Engine Lab"
    git add -A
    git commit -m "!COMMIT_MSG!"
    if errorlevel 1 (
        echo [ERROR] Fallo al crear el commit.
        pause
        exit /b 1
    )
) else (
    echo   [OK] Working tree limpio, no hay cambios nuevos que commitear.
)

echo.
echo [4/4] Subiendo rama 'main' a GitHub...
git branch -M main
git push -u origin main
if errorlevel 1 (
    echo.
    echo [ERROR] No se pudo completar el push a GitHub.
    echo Verifica que el repositorio exista en GitHub y que estes autenticado.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo   [OK] REPOSITORIO SUBIDO CORRECTAMENTE A GITHUB
echo ============================================================
pause
exit /b 0
