@echo off
rem Reruns the parameter ladder (Python replica, MES and MGC), rebuilds the research dashboard
rem and opens it on the MES vs MGC tab. Double-click to run; takes about 2 minutes.
cd /d "%~dp0"
echo Running the parameter ladder for MES and MGC (about 2 minutes)...
python ladder.py MES MGC
if errorlevel 1 (
  echo.
  echo The ladder run failed; see the messages above.
  pause
  exit /b 1
)
start "" "file:///C:/Users/mrwal/Dropbox/Trading/NinjaTrader/ResearchStatistics/dashboard.html#instruments"
