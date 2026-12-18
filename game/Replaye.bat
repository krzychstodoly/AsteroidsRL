@echo off
rem Przegladarka replayow (okno). Opcjonalnie: Replaye.bat KATALOG
start "" "%~dp0python\.venv\Scripts\pythonw.exe" "%~dp0python\scripts\replay_gui.py" %*
