@echo off
rem Reruns the parameter ladder (Python replica, MES, MGC and M2K), rebuilds the research dashboard
rem and opens it on the MES vs MGC tab. Double-click to run; takes about 3 minutes.
cd /d "%~dp0"
echo Running the parameter ladder for MES, MGC and M2K (about 3 minutes)...
python ladder.py MES MGC M2K
if errorlevel 1 (
  echo.
  echo The ladder run failed; see the messages above.
  pause
  exit /b 1
)
start "" "file:///C:/Users/mrwal/Dropbox/Trading/NinjaTrader/ResearchStatistics/dashboard.html#instruments"
