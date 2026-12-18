@echo off
setlocal EnableExtensions

rem 即使双击启动，也始终从项目目录运行。
set "PROJECT_DIR=%~dp0"
rem 优先使用仓库内的虚拟环境，同时兼容原先位于父目录的虚拟环境。
set "PYTHON=%PROJECT_DIR%.venv\Scripts\python.exe"
set "PYTHONW=%PROJECT_DIR%.venv\Scripts\pythonw.exe"
if not exist "%PYTHON%" set "PYTHON=%PROJECT_DIR%..\.venv\Scripts\python.exe"
if not exist "%PYTHONW%" set "PYTHONW=%PROJECT_DIR%..\.venv\Scripts\pythonw.exe"
set "ENTRY=%PROJECT_DIR%gui_main.py"
set "LOG_DIR=%PROJECT_DIR%outputs\gui"
set "LOG_FILE=%LOG_DIR%\gui_startup.log"
set "CHECK_LOG=%TEMP%\sudoku_gui_dependency_check.log"

pushd "%PROJECT_DIR%" >nul

if not exist "%PYTHON%" goto :missing_venv
if not exist "%PYTHONW%" goto :missing_venv
if not exist "%ENTRY%" goto :missing_entry

rem 启动前快速检查 Python 和必需的运行模块。
"%PYTHON%" -c "import importlib.util,sys; names=('cv2','numpy','PIL','PyQt6','torch','torchvision','sklearn'); missing=[name for name in names if importlib.util.find_spec(name) is None]; print('Missing modules: '+', '.join(missing) if missing else 'Runtime modules found'); sys.exit(1 if missing else 0)" >"%CHECK_LOG%" 2>&1
if errorlevel 1 goto :environment_error

if /I "%~1"=="--check" goto :full_check
if /I "%~1"=="--console" goto :console_mode
if not "%~1"=="" goto :usage

if not exist "%LOG_DIR%" mkdir "%LOG_DIR%" >nul 2>&1
echo.>>"%LOG_FILE%"
echo [%date% %time%] Starting Sudoku Recognition GUI...>>"%LOG_FILE%"
start "Sudoku Recognition" /D "%PROJECT_DIR%" "%PYTHONW%" "%ENTRY%" 1>>"%LOG_FILE%" 2>&1
if errorlevel 1 goto :launch_error

popd >nul
exit /b 0

:console_mode
echo Starting Sudoku Recognition in console mode...
echo Close the GUI to return to this window.
echo.
"%PYTHON%" "%ENTRY%"
set "APP_EXIT_CODE=%ERRORLEVEL%"
if not "%APP_EXIT_CODE%"=="0" (
    echo.
    echo The application exited with error code %APP_EXIT_CODE%.
    pause
)
popd >nul
exit /b %APP_EXIT_CODE%

:full_check
rem 显式检查模式还会导入二进制依赖，以发现 DLL 或 ABI 错误。
"%PYTHON%" -c "import cv2, numpy, PIL, PyQt6, torch, torchvision, sklearn" >"%CHECK_LOG%" 2>&1
if errorlevel 1 goto :environment_error
echo Environment check passed.
"%PYTHON%" --version
echo GUI entry: %ENTRY%
echo Startup log: %LOG_FILE%
popd >nul
exit /b 0

:missing_venv
echo [ERROR] Project virtual environment was not found:
echo %PYTHON%
echo.
echo Create .venv in the parent directory and install requirements.txt first.
goto :failed

:missing_entry
echo [ERROR] GUI entry was not found:
echo %ENTRY%
goto :failed

:environment_error
echo [ERROR] The virtual environment is broken or a runtime package is missing.
echo.
type "%CHECK_LOG%"
echo.
echo Suggested repair command:
echo "%PYTHON%" -m pip install -r "%PROJECT_DIR%requirements.txt"
goto :failed

:launch_error
echo [ERROR] Failed to start the GUI process.
echo Run this command to view the detailed error:
echo "%~f0" --console
goto :failed

:usage
echo Usage:
echo   Double-click this file          Start the GUI silently
echo   "%~nx0" --console             Start with a debug console
echo   "%~nx0" --check               Check the environment only
goto :failed

:failed
echo.
pause
popd >nul
exit /b 1
