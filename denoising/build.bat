@echo off
rem Builds build\denoise.exe with Visual Studio (MSVC) and OpenMP.
rem /openmp:llvm       OpenMP 3.1+ runtime (tasks, collapse); plain /openmp is only OpenMP 2.0
rem /openmp:experimental  enables "omp simd" in MSVC
rem /wd4849            MSVC ignores "reduction" inside "simd" (GCC/Clang use it); hide that warning
setlocal
cd /d "%~dp0"

if defined VCINSTALLDIR goto compile
set "VCVARS="
for /d %%v in ("%ProgramW6432%\Microsoft Visual Studio\*" "%ProgramFiles%\Microsoft Visual Studio\*") do (
    for /d %%e in ("%%~v\*") do (
        if exist "%%~e\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%%~e\VC\Auxiliary\Build\vcvars64.bat"
    )
)
if not defined VCVARS (
    echo Visual Studio not found. Install it with the "Desktop development with C++" workload.
    exit /b 1
)
call "%VCVARS%" >nul || exit /b 1

:compile
if not exist build mkdir build
cl /nologo /O2 /EHsc /std:c++17 /openmp:llvm /openmp:experimental /W3 /wd4849 ^
   src\main.cpp src\filters.cpp src\sorting.cpp src\experiments.cpp /Fo:build\ /Fe:build\denoise.exe
if errorlevel 1 exit /b 1
echo.
echo Built build\denoise.exe
