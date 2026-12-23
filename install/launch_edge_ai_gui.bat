@echo off
setlocal
cd /d "%~dp0.."

call edge-ai\env\Scripts\activate.bat
python -m gui.app
