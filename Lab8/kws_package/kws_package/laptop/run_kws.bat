@echo off
cd /d "%~dp0"
set PY=python
where py >nul 2>nul && set PY=py
echo Using %PY%
%PY% --version
%PY% -m pip install numpy sounddevice pyserial
%PY% laptop_kws.py --port auto
pause
