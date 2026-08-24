@echo off
set "PYTHON=C:\Users\ASUS\miniforge3\envs\GPTSoVits\python.exe"
if not exist "%PYTHON%" (
  echo GPTSoVits Python environment was not found.
  exit /b 1
)
"%PYTHON%" "%~dp0gpt_sovits_pipeline.py" %*