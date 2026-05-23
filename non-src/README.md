# Development Artifacts Directory

This directory contains development-related files that are not required for the core VDBaaS submission but are preserved for reference and understanding of the development process.

## Contents

### `analysis/`
Contains 51 Python scripts used for debugging, diagnostics, and analysis during development:
- `analyze_*.py` — Dataset and system analysis scripts
- `check_*.py` — Verification and sanity check scripts  
- `compare_*.py` — Result comparison and analysis
- `deep_dive_*.py` — Detailed investigative analysis
- `diagnostic_*.py` — Performance diagnostics
- `_tmp_*.py` — Temporary experimental scripts

These scripts were created to understand system behavior, verify fixes, and explore potential optimizations.

### `notes/`
Session transcripts, work documentation, and planning notes:
- `VDBAaS_Session_3_FULL(02-05 early morning).md` — Comprehensive session transcript
- `learnandread-VDB-Phase4.md` — Learning and research notes
- `CODE_REVIEW.md` — Code review notes
- `EXECUTION_PLAN.md` — Implementation planning
- `HANDOFF_BENCHMARK_CONTEXT.md` — Benchmark setup context
- `Summary` — Quick reference summary

These files document the development process, key decisions, and debugging sessions.

### `paper/`
Paper materials and related artifacts including figures, tables, and draft content.

### `data_full/`
Contains the complete `data/` directory with:
- `workloads/` — Full BEIR and QReCC datasets
- `permanent/` — Tier-1 FAISS indices
- `dynamic/` — Dynamic cache indices
- `cache/` — Model and dataset cache files
- `qrecc/` — QReCC-specific data

**Note**: These directories are symlinked from the root as `data/` for convenience.

### `models_cache/`
Pre-downloaded embedding models from Hugging Face:
- `models--BAAI--bge-small-en-v1.5/` and others
- Cached model weights for fast initialization

**Note**: This directory is symlinked from the root as `models/` for convenience.

### `benchmark_results_archive/`
Previous benchmark run results (development iterations):
- Individual run directories with metrics and logs
- Result JSON files and experiment metadata
- Historical log files from benchmark executions

The most recent successful run is kept in the main `benchmark/results/` directory.

## Size Note

This directory contains ~1.7 GB of data and models. For CLEF submission, you can exclude this directory:

```bash
git archive --format=tar.gz -o submission.tar.gz HEAD -- \
  --exclude='non-src' \
  'src/' 'benchmark/' 'scripts/' 'README.md' 'requirements.txt'
```

This creates a minimal submission (~50 MB) with only the core code and documentation.

## Using These Files

- **For understanding development**: Review `notes/` for context and decision-making
- **For debugging**: The `analysis/` scripts can help understand system behavior
- **For re-running experiments**: The archived benchmark results show configurations that worked
- **For data access**: The full data is available for offline work or supplementary analysis

## Not Required for Core Submission

The core VDBaaS system (`src/`, `benchmark/`, `scripts/`) functions independently. This directory is purely for reference and development continuity.
