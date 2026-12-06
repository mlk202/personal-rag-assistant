@echo off
title Update Data
cd /d "%USERPROFILE%\develop\personal-rag-assistant"
call venv\Scripts\activate.bat
python update.py
echo.
echo If the assistant is open, restart it to use the new data.
pause
