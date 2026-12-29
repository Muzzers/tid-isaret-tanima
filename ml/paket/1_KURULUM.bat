@echo off
cd /d "%~dp0"
where uv >nul 2>nul
if errorlevel 1 winget install --id astral-sh.uv -e --accept-source-agreements --accept-package-agreements
where uv >nul 2>nul
if errorlevel 1 goto uvyok
if not exist ".venv\Scripts\python.exe" uv venv --python 3.12 .venv
if errorlevel 1 goto hata
uv pip install --python ".venv\Scripts\python.exe" numpy==2.5.4
if errorlevel 1 goto hata
uv pip install --python ".venv\Scripts\python.exe" torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 goto hata
".venv\Scripts\python.exe" ml\cumle\calistir.py kontrol
goto son
:uvyok
echo uv kuruldu ama bu pencere gormuyor. Pencereyi kapatip 1_KURULUM.bat dosyasini TEKRAR calistirin.
goto son
:hata
echo HATA: kurulum tamamlanamadi. Yukaridaki yaziyi Ahmet'e gonderin.
:son
pause
