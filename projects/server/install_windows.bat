@echo off
setlocal
python -B "%~dp0install.py" %*
exit /b %ERRORLEVEL%
