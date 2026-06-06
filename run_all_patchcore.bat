@echo off
setlocal enabledelayedexpansion

echo ============ PatchCore Full Pipeline ============
echo Started: %DATE% %TIME%
echo.

echo ---- Step 1/6: Build MVTec bottle memory bank ----
python _build_mvtec_mb.py --category bottle --max_normal 20
if %errorlevel% neq 0 echo FAILED & exit /b %errorlevel%
echo.

echo ---- Step 2/6: Build MVTec cable memory bank ----
python _build_mvtec_mb.py --category cable --max_normal 20
if %errorlevel% neq 0 echo FAILED & exit /b %errorlevel%
echo.

echo ---- Step 3/6: Evaluate MVTec bottle ----
python _mvtec_pc_eval.py --category bottle
if %errorlevel% neq 0 echo FAILED & exit /b %errorlevel%
echo.

echo ---- Step 4/6: Evaluate MVTec cable ----
python _mvtec_pc_eval.py --category cable
if %errorlevel% neq 0 echo FAILED & exit /b %errorlevel%
echo.

echo ---- Step 5/6: Build MT memory bank ----
python _build_mt_mb.py --max_normal 30
if %errorlevel% neq 0 echo FAILED & exit /b %errorlevel%
echo.

echo ---- Step 6/6: Evaluate MT ----
python _mt_pc_eval.py
if %errorlevel% neq 0 echo FAILED & exit /b %errorlevel%
echo.

echo ============ All Done ============
echo Finished: %DATE% %TIME%
pause
