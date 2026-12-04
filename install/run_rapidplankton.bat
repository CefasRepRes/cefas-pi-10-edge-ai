@echo off
setlocal
title Rapid Plankton

echo(
echo    Loading plankton gui
echo(

echo           .-.
echo        '-( o )-'
echo       (          )
echo        '-(    )-'
echo       (          )
echo        '-(____)-'
echo             \
echo              \~~~~
echo(

cd /d "%~dp0.."
call edge-ai\env\Scripts\activate.bat
python -m gui.app