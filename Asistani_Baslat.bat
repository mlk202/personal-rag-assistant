@echo off
title Personal RAG Assistant
cd /d "%USERPROFILE%\develop\personal-rag-assistant"
call venv\Scripts\activate.bat
echo Asistan baslatiliyor... Tarayici birazdan acilacak.
echo Kapatmak icin bu pencereyi kapatabilirsin.
python -m streamlit run app.py
pause
