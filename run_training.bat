@echo off
REM Quick Start Script for Two-Phase Training
REM This script runs the complete training pipeline

echo ============================================================
echo   RP8 Two-Phase Training Pipeline
echo   Phase 1: Supervised Pre-training on WSN-DS Dataset
echo   Phase 2: RL Fine-tuning in Simulation
echo ============================================================
echo.

REM Check if dataset exists
if not exist "DATASET\WSN-DS.csv" (
    echo ERROR: WSN-DS.csv not found in DATASET folder!
    echo Please ensure the dataset is in: DATASET\WSN-DS.csv
    pause
    exit /b 1
)

echo Dataset found!
echo.

REM Prompt user for sample fraction
echo Choose sample fraction (affects speed and memory):
echo   1) 0.05 (5%% - Very fast, for testing)
echo   2) 0.10 (10%% - Fast, good for initial runs)
echo   3) 0.30 (30%% - Moderate, balanced)
echo   4) 1.00 (100%% - Full dataset, slow but best results)
echo.

set /p choice="Enter choice (1-4): "

if "%choice%"=="1" set SAMPLE_FRAC=0.05
if "%choice%"=="2" set SAMPLE_FRAC=0.10
if "%choice%"=="3" set SAMPLE_FRAC=0.30
if "%choice%"=="4" set SAMPLE_FRAC=1.00

if not defined SAMPLE_FRAC (
    echo Invalid choice! Using default 0.10
    set SAMPLE_FRAC=0.10
)

echo.
echo Using sample fraction: %SAMPLE_FRAC%
echo.
echo Starting training...
echo.

REM Run the training pipeline
python train_twophase.py --phase both --sample_frac %SAMPLE_FRAC%

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo ERROR: Training failed!
    echo Check the error messages above.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo   Training Complete!
echo ============================================================
echo.
echo Generated files:
echo   - processed_data/ : Preprocessed dataset
echo   - pretrained_models/ : Trained models
echo   - phase1_training_curves.png : Supervised learning plots
echo   - phase2_rl_training.png : RL fine-tuning plots
echo   - *.csv : Training metrics
echo.
echo You can now compare results with the original training:
echo   python main.py  (for random initialization baseline)
echo.
pause
