@echo off
setlocal

REM Load env vars from .env
for /f "usebackq tokens=1,* delims==" %%a in ("C:\Users\makar\new_vdb_testing\.env") do (
    set "%%a=%%b"
)

REM Override for cluster 2
set QDRANT_URL=%QDRANT_URL_2%
set QDRANT_API_KEY=%QDRANT_API_KEY_2%
set QDRANT_COLLECTION=hybrid_vdb_qrecc

echo Running QReCC full_hybrid on Cluster 2...
echo QDRANT_URL=%QDRANT_URL%
echo COLLECTION=%QDRANT_COLLECTION%

C:\Users\makar\miniconda3\python.exe -m benchmark.benchmark --variant full_hybrid --manifest-file "C:\Users\makar\new_vdb_testing\benchmark\workloads\qrecc\session_manifest_quick.jsonl" --top-k 5 --output-name "v2\qrecc_full_hybrid"

echo DONE full_hybrid