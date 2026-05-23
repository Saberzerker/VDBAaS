@echo off
REM Release-04 V2 Benchmark Runner
REM Runs benchmarks with env var overrides for dual-cluster support

setlocal enabledelayedexpansion

set PYTHON=C:\Users\makar\miniconda3\python.exe
set PROJECT=C:\Users\makar\new_vdb_testing

REM Load .env
for /f "usebackq tokens=1,* delims==" %%a in ("%PROJECT%\.env") do (
    set "%%a=%%b"
)

REM === QReCC on Cluster 2 ===
set QDRANT_URL=%QDRANT_URL_2%
set QDRANT_API_KEY=%QDRANT_API_KEY_2%
set QDRANT_COLLECTION=hybrid_vdb_qrecc

echo === Running QReCC full_hybrid on Cluster 2 ===
%PYTHON% -m benchmark.benchmark --variant full_hybrid --manifest-file "%PROJECT%\benchmark\workloads\qrecc\session_manifest.jsonl" --top-k 5 --output-name "v2\qrecc_full_hybrid"

echo === Running QReCC parallel_hybrid on Cluster 2 ===
%PYTHON% -m benchmark.benchmark --variant parallel_hybrid --manifest-file "%PROJECT%\benchmark\workloads\qrecc\session_manifest.jsonl" --top-k 5 --output-name "v2\qrecc_parallel_hybrid"

echo === Running QReCC reactive_cache on Cluster 2 ===
%PYTHON% -m benchmark.benchmark --variant reactive_cache --manifest-file "%PROJECT%\benchmark\workloads\qrecc\session_manifest.jsonl" --top-k 5 --output-name "v2\qrecc_reactive_cache"

echo === Running QReCC cloud_only on Cluster 2 ===
%PYTHON% -m benchmark.benchmark --variant cloud_only --manifest-file "%PROJECT%\benchmark\workloads\qrecc\session_manifest.jsonl" --top-k 5 --output-name "v2\qrecc_cloud_only"

echo === Running QReCC local_full on Cluster 2 ===
%PYTHON% -m benchmark.benchmark --variant local_full --manifest-file "%PROJECT%\benchmark\workloads\qrecc\session_manifest.jsonl" --top-k 5 --output-name "v2\qrecc_local_full"

REM === BEIR on Cluster 1 ===
set QDRANT_URL=%QDRANT_URL_2%
set QDRANT_API_KEY=%QDRANT_API_KEY_2%

echo === Running BEIR NFCorpus full_hybrid on Cluster 2 ===
set QDRANT_COLLECTION=hybrid_vdb_beir_nfcorpus
%PYTHON% -m benchmark.benchmark --variant full_hybrid --manifest-file "%PROJECT%\benchmark\workloads\beir\nfcorpus\queries_manifest.jsonl" --top-k 5 --output-name "v2\beir_nfcorpus_full_hybrid"

echo === Running BEIR SciFact full_hybrid on Cluster 2 ===
set QDRANT_COLLECTION=hybrid_vdb_beir_scifact
%PYTHON% -m benchmark.benchmark --variant full_hybrid --manifest-file "%PROJECT%\benchmark\workloads\beir\scifact\queries_manifest.jsonl" --top-k 5 --output-name "v2\beir_scifact_full_hybrid"

echo ALL DONE