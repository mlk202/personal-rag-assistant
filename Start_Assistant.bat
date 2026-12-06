@echo off
title Personal RAG Assistant
cd /d "%USERPROFILE%\develop\personal-rag-assistant"
call venv\Scripts\activate.bat
echo Starting the assistant... the browser will open in a moment.
echo Close this window to stop the assistant.
python -m streamlit run app.py
pause
