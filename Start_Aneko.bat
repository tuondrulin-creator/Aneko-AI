@echo off
:: ══════════════════════════════════════════════════════════════
:: UPRAV: Nastav cestu ke složce projektu (tam kde je server.py)
:: ══════════════════════════════════════════════════════════════
set "PROJECT_DIR=%~dp0"
cd /d "%PROJECT_DIR%"
title Aneko AI Waifu
chcp 65001 >nul 2>&1

echo ================================================
echo   Aneko AI Waifu - Launcher
echo ================================================
echo.
echo   Vyber rezim spusteni:
echo.
echo   [1] WebUI only  (chat, TTS, image gen)
echo   [2] WebUI + Minecraft bot
echo   [3] WebUI + Telegram bot
echo   [4] WebUI + Minecraft bot + Telegram bot
echo   [5] Vse (WebUI + MC bot + Telegram + ComfyUI)
echo.
echo ================================================
echo.

set /p "CHOICE=Zvol rezim (1-5): "

:: Defaults
set "START_MC=0"
set "START_TG=0"
set "START_COMFY=0"

if "%CHOICE%"=="1" (
    set "START_COMFY=1"
    echo.
    echo  --- Rezim: WebUI only ---
)
if "%CHOICE%"=="2" (
    set "START_MC=1"
    echo.
    echo  --- Rezim: WebUI + Minecraft bot ---
)
if "%CHOICE%"=="3" (
    set "START_TG=1"
    set "START_COMFY=1"
    echo.
    echo  --- Rezim: WebUI + Telegram bot ---
)
if "%CHOICE%"=="4" (
    set "START_MC=1"
    set "START_TG=1"
    set "START_COMFY=1"
    echo.
    echo  --- Rezim: WebUI + MC bot + Telegram ---
)
if "%CHOICE%"=="5" (
    set "START_MC=1"
    set "START_TG=1"
    set "START_COMFY=1"
    echo.
    echo  --- Rezim: Vse ---
)

echo.
echo ------------------------------------------------

:: --- Env vars (nastav PRED spustenim serveru, child procesy zdedi) ---
if "%START_TG%"=="1" (
    set "ANEKO_TELEGRAM=1"
    echo [+] Telegram bot: POVOLEN
) else (
    set "ANEKO_TELEGRAM=0"
    echo [-] Telegram bot: vypnut
)

if "%START_MC%"=="1" (
    set "ANEKO_MINECRAFT=1"
    echo [+] Minecraft mod: POVOLEN
) else (
    set "ANEKO_MINECRAFT=0"
)

:: --- STT Worker ---
echo [1] Spoustim STT Worker...
start "STT Worker" cmd /k "cd /d "%PROJECT_DIR%" && python Stt_worker.py"

:: --- RVC Server (ne pro MC-only mod) ---
if "%START_MC%"=="1" if "%START_TG%"=="0" (
    echo [-] RVC Server: preskocen (Minecraft nepouziva RVC)
) else (
    echo [2] Spoustim RVC Server...
    start "RVC Server" cmd /k "cd /d "%PROJECT_DIR%" && rvc_venv\Scripts\python.exe rvc_server.py"
)

:: --- ComfyUI (volitelne) ---
:: UPRAV: Nastav cestu ke ComfyUI spousteci, nebo smazat pokud ComfyUI nepouzivas
if "%START_COMFY%"=="1" (
    echo [+] Spoustim ComfyUI...
    :: start "ComfyUI" cmd /k "cd /d "%PROJECT_DIR%" && cesta_ke_comfyui.bat"
    echo     [!!] ComfyUI cesta neni nastavena — uprav Start_Aneko.bat
)

:: --- VSeeFace (volitelne, avatar) ---
:: UPRAV: Nastav cestu k VSeeFace.exe, nebo zakomentuj pokud nepouzivas avatar
:: start "VSeeFace" "%PROJECT_DIR%\VSeeFace\VSeeFace.exe"

echo.

:: --- Spusteni serveru ---
if "%START_MC%"=="1" (
    :: S MC botem: server na pozadi, pak bot
    echo [3] Spoustim Aneko server...
    start "Aneko Server" cmd /k "set ANEKO_MINECRAFT=1&& cd /d %PROJECT_DIR% && python server.py"

    echo     Cekam 10 sekund nez server nastartuje...
    timeout /t 10 /nobreak >nul

    :: UPRAV: Cesta k Minecraft botu (pokud pouzivas)
    echo [4] Spoustim Minecraft bot...
    start "Minecraft Bot" cmd /k "cd /d "%PROJECT_DIR%\Minecraft_bot" && node aneko_bot.js"

    echo.
    echo ================================================
    echo   Aneko bezi!
    echo   WebUI:       http://localhost:8765
    echo   MC Bot API:  http://localhost:3001
    echo ================================================
) else (
    :: Bez MC bota: server v popredi
    echo [3] Spoustim Aneko server...
    start "Aneko Server" cmd /k "cd /d "%PROJECT_DIR%" && python server.py"
    echo.
    echo ================================================
    echo   Aneko bezi!
    echo   WebUI: http://localhost:8765
    echo ================================================
)

:: --- Health check (ceka az vsechny sluzby nastartuji) ---
echo.
echo Cekam 30 sekund nez vsechny sluzby nastartuji...
timeout /t 30 /nobreak >nul
call :healthcheck
pause
goto :eof

:healthcheck
echo.
echo ------------------------------------------------
echo   Kontrola sluzeb...
echo ------------------------------------------------
powershell -Command "try { $null = Invoke-WebRequest -Uri 'http://127.0.0.1:8766' -TimeoutSec 2 -ErrorAction Stop; Write-Host '  [OK] STT Worker' } catch { Write-Host '  [!!] STT Worker - nedostupny' }"
powershell -Command "try { $null = Invoke-WebRequest -Uri 'http://127.0.0.1:8770' -TimeoutSec 2 -ErrorAction Stop; Write-Host '  [OK] RVC Server' } catch { Write-Host '  [!!] RVC Server - nedostupny' }"
powershell -Command "try { $null = Invoke-WebRequest -Uri 'http://localhost:8765/health' -TimeoutSec 5 -ErrorAction Stop; Write-Host '  [OK] Aneko Server' } catch { Write-Host '  [!!] Aneko Server - nedostupny' }"
powershell -Command "try { $null = Invoke-WebRequest -Uri 'http://127.0.0.1:8000/system_stats' -TimeoutSec 3 -ErrorAction Stop; Write-Host '  [OK] ComfyUI' } catch { Write-Host '  [!!] ComfyUI - nedostupny (normalni pokud neni spusten)' }"
echo ------------------------------------------------
goto :eof
