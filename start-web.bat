@echo off
cd /d "%~dp0"
echo Membuka aplikasi di http://localhost:8000/web/
start "" http://localhost:8000/web/
py -m http.server 8000
