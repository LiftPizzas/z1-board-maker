@echo off
title Laser trace maker - %~nx0
set "PY=E:\Claude Projects\tools\python\venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" "%~dp0makeprobe.py" %*
pause
