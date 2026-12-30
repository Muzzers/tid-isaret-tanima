@echo off
cd /d "%~dp0"
set AD=%1
if "%AD%"=="" set AD=canli_s0
if not exist ".venv-convert\Scripts\python.exe" uv venv --python 3.12 .venv-convert
if errorlevel 1 goto hata
uv pip install --python ".venv-convert\Scripts\python.exe" tensorflow==2.21.0 keras==3.15.1 numpy==2.5.4
if errorlevel 1 goto hata
".venv\Scripts\python.exe" ml\cumle\tflite_cevir.py disa %AD%
if errorlevel 1 goto hata
".venv-convert\Scripts\python.exe" ml\cumle\tflite_cevir.py cevir %AD%
if errorlevel 1 goto hata
echo Bitti: cikti\%AD%_int8.tflite
goto son
:hata
echo HATA: cevirme tamamlanamadi.
:son
pause
