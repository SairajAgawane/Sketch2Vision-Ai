@echo off
title Sketch2Vision AI - Facial Sketch-to-Realistic Image Generation System
cd /d "%~dp0"
echo ======================================================================
echo  Sketch2Vision AI - Facial Sketch-to-Photo Generation System
echo  Model: Sketch2Vision-FaceGAN v2 (Sharp Res-UNet 6-Level)
echo  Server URL: http://localhost:5000
echo ======================================================================
echo.
if exist "C:\Users\saira\AppData\Local\Programs\Python\Python311\python.exe" (
    "C:\Users\saira\AppData\Local\Programs\Python\Python311\python.exe" backend\app.py
) else (
    python backend\app.py
)
pause
