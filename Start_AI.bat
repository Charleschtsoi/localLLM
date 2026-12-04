@echo off
setlocal EnableExtensions EnableDelayedExpansion

color 0A
set "ROOT=%~dp0"
set "EXIT_CODE=1"
set "PYTHON_EXE="

REM Isolate portable WinPython from host user site-packages and avoid writing .pyc files to USB.
set "PYTHONNOUSERSITE=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONUTF8=1"

pushd "%ROOT%" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Unable to access project root: %ROOT%
    goto :fail
)

for /D %%D in ("%ROOT%WinPython\python-3.*.amd64") do (
    if exist "%%~fD\python.exe" (
        set "PYTHON_EXE=%%~fD\python.exe"
        goto :python_found
    )
)

for /R "%ROOT%WinPython" %%F in (python.exe) do (
    if not defined PYTHON_EXE (
        set "PYTHON_EXE=%%~fF"
    )
)

:python_found
if not defined PYTHON_EXE (
    echo [ERROR] Portable Python executable not found under "%ROOT%WinPython".
    echo Expected something like "WinPython\python-3.10.x.amd64\python.exe".
    goto :fail
)

if not exist "%ROOT%src\chat.py" (
    echo [ERROR] Missing script: "%ROOT%src\chat.py"
    goto :fail
)

echo Using Python: "%PYTHON_EXE%"
"%PYTHON_EXE%" "%ROOT%src\chat.py" %*
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
    goto :fail
)

popd >nul 2>&1
exit /b 0

:fail
echo.
echo [ERROR] AI launcher exited with code %EXIT_CODE%.
echo Press any key to close...
pause >nul
popd >nul 2>&1
exit /b %EXIT_CODE%
