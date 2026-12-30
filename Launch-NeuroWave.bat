@echo off
rem Launch NeuroWave Explorer on Windows.
rem   Launch-NeuroWave.bat [options]        start the app without a console window
rem   Launch-NeuroWave.bat debug [options]  run in this console with --debug logging
rem The first run creates .venv and installs requirements.txt; later runs reinstall
rem only when requirements.txt differs from the copy kept in .venv\requirements.stamp.
setlocal EnableExtensions

cd /d "%~dp0"
if not exist "app\main.py" (
    echo [NeuroWave] app\main.py was not found in "%CD%".
    echo [NeuroWave] Keep Launch-NeuroWave.bat in the NeuroWave Explorer project folder.
    pause
    exit /b 1
)

set "VENV_PY=%CD%\.venv\Scripts\python.exe"
set "VENV_PYW=%CD%\.venv\Scripts\pythonw.exe"
if exist "%VENV_PY%" goto deps

set "PY="
py -3 -c "import sys" >nul 2>&1
if not errorlevel 1 set "PY=py -3"
if defined PY goto make_venv
python -c "import sys" >nul 2>&1
if not errorlevel 1 set "PY=python"
if defined PY goto make_venv
echo [NeuroWave] Python 3 was not found.
echo [NeuroWave] Install Python 3.12 or newer from https://www.python.org/downloads/
echo [NeuroWave] and tick "Add python.exe to PATH" (or install the py launcher), then run this again.
pause
exit /b 1

:make_venv
echo [NeuroWave] Creating the virtual environment in .venv ...
%PY% -m venv .venv
if errorlevel 1 (
    echo [NeuroWave] Could not create .venv.
    pause
    exit /b 1
)

:deps
if not exist ".venv\requirements.stamp" goto install
fc /b "requirements.txt" ".venv\requirements.stamp" >nul 2>&1
if errorlevel 1 goto install
goto launch

:install
echo [NeuroWave] Installing requirements (first run or requirements.txt changed) ...
"%VENV_PY%" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 (
    echo [NeuroWave] Installing requirements failed. See the messages above.
    pause
    exit /b 1
)
copy /y "requirements.txt" ".venv\requirements.stamp" >nul

:launch
if /i "%~1"=="debug" goto debug
start "" "%VENV_PYW%" -m app.main %*
exit /b 0

:debug
set "ARGS="
:collect
shift
if "%~1"=="" goto run_debug
set ARGS=%ARGS% %1
goto collect

:run_debug
"%VENV_PY%" -m app.main --debug%ARGS%
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo.
    echo [NeuroWave] The app exited with code %RC%.
    pause
)
exit /b %RC%
