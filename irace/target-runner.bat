@echo off
REM Alvo do irace (Windows nativo).
REM irace chama:  target-runner.bat <config_id> <instance_id> <seed> <instance> <params...>
setlocal enabledelayedexpansion
set "HERE=%~dp0"
set "SEED=%3"
set "INSTANCE=%4"
shift & shift & shift & shift
set "PARAMS="
:loop
if "%~1"=="" goto run
set "PARAMS=!PARAMS! %~1"
shift
goto loop
:run
if "%PYTHON%"=="" set "PYTHON=python"
"%PYTHON%" "%HERE%runner\target_runner.py" --instance "%INSTANCE%" --seed "%SEED%" %PARAMS%
