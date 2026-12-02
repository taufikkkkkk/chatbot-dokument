@echo off
title DocSum AI - Offline Document Summarizer
cd /d "%~dp0"
echo Menjalankan DocSum AI Chatbot (Offline Mode - GPU CUDA)...
start "" cmd /c "timeout /t 3 /nobreak >nul && start http://127.0.0.1:5000"
"C:\Users\USER\AppData\Local\Programs\Python\Python311\python.exe" app.py
pause
