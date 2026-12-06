@echo off
title Verileri Guncelle
cd /d "%USERPROFILE%\develop\personal-rag-assistant"
call venv\Scripts\activate.bat
python update.py
echo.
echo Asistan aciksa, yeni verileri gormesi icin asistani kapatip yeniden ac.
pause
