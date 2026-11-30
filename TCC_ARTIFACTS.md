# TCC Branch Artifacts Inventory (`v1.1` Frozen Historical Snapshot)

This branch (`tcc`) is a **permanently frozen historical snapshot** of **UniDS Platform v1.1**, preserving every software artifact, dataset, script, and audit log used in the undergraduate thesis (*Trabalho de Graduação II — Engenharia de Computação, UFRGS, 2026*). It **will never be updated to v1.2+**. Active development and clean user releases remain exclusively on [`main`](https://github.com/bpm-research-lab-ufrgs/Unified-Decision-Support-Platform).

## Repository Contents in `tcc`

| Path | Description |
| :--- | :--- |
| `app.py`, `core/`, `dashboard/`, `features/`, `lib/`, `utils/`, `.streamlit/` | Complete **v1.1** application source code (identical to `main`). |
| `articles-RITA-simplified.csv`, `Asano-original-simplified.csv` | Public curated RITA dataset and benchmark metadata shipped with the platform. |
| `data_benchmark/pubmed_bpm_10k.csv` | 10,000-record PubMed BPM corpus used across validation experiments E1–E3. |
| `multisource/` | 16 export files across 9 bibliographic sources (8 article databases totaling 35,419 raw records + 2 DOAJ journal catalogs totaling 23,584 OOD stress-test entries). |
| `scripts_experimentos/` | Headless verification harnesses (`benchmark_tg2.py`, `benchmark_platform_harness.py`, `benchmark_asano_harness.py`, `harvest_logs.py`, `smoke_test_logs.py`), disjoint batches, JSON/CSV summaries, and generated LaTeX tables. |
| `biliographic_analysis_on_indicators/` | Precursor single-source synchronous prototype (Asano et al., 2026) evaluated in Experiment E2. |
| `Projects/` | Consolidated PUAC execution logs, screening states (`prisma_state.json`), sessions, and exports across `EXP_SMOKE_TEST`, `Default_Project`, `Rita_v1-1`, and `Multisource`. |
| `legacy/` | Pre-PUAC historical logs (`legacy/logs/`, Aug–Sep 2026) and early legacy scripts preserved for provenance. |

## Security & GitHub File-Size Notes

1. **No Personal API Keys, Secrets, or Local Caches:** `openalex_keys.txt`, `.env`, `*.key`, Python bytecode (`__pycache__/`), runtime caches (`utils/cache/`), gender inference caches (`legacy/logs/gender_cache*.json`), translation caches (`legacy/logs/translation_cache.json`), and local filesystem user paths (`C:\\Users\\...`) are stripped. In `scripts_experimentos/benchmark_platform_harness.py`, API keys are resolved at runtime from `OPENALEX_API_KEY` or a local user-provided `openalex_keys.txt` (running cleanly in Keyless Mode when omitted).
2. **Compressed Large Exports (`.csv.gz`):** Because GitHub enforces a 100 MB single-file limit, three intermediate multi-source CSV artifacts exceeding 100 MB are stored lossless via `gzip`:
   - `Projects/Multisource/master_dataset.csv.gz`
   - `Projects/Multisource/uploaded_candidates.csv.gz`
   - `Projects/Multisource/exports/bibliometric_stratified_results_2611151837.csv.gz`

   `scripts_experimentos/benchmark_tg2.py` reads `.csv.gz` transparently via `pandas.read_csv`, or you can decompress them manually in terminal:
   ```bash
   gzip -dk Projects/Multisource/master_dataset.csv.gz
   gzip -dk Projects/Multisource/uploaded_candidates.csv.gz
   gzip -dk Projects/Multisource/exports/bibliometric_stratified_results_2611151837.csv.gz
   ```
