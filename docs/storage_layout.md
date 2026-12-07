# Team storage layout

This is an optional filesystem convention for the CS-433 team. It does not change the course's Nanochat tools, its data preparation pipeline, or its compute ledger. Code and reproducible configurations live in Git; large inputs and evidence live outside Git. Never use a smoke or exploratory root for the final training run.

From the repository root, initialize a sibling `storage/` using `bash runs/init_storage.sh`. To choose another location, pass a dedicated absolute path, e.g. `bash runs/init_storage.sh /scratch/$USER/cs433_storage` (quote paths containing spaces). `PROJECT_STORAGE_ROOT` is an optional default for this initializer only. This creates empty working directories and a README if absent, never fetches inputs, and does not export `NANOCHAT_BASE_DIR`. The initializer is repeatable; it preserves existing files. Keep the established team shared `/work/cs-433/team_mlck/nanochat` input store separate.

| Directory | Purpose |
|---|---|
| `nanochat/` | Optional local general-purpose storage; not implicitly selected. |
| `nanochat_smoke/` | Technical smoke tests, not experiment evidence. |
| `nanochat_e2_analysis/` | Exploratory prepared subsets and samples; not production data. |
| `nanochat_e2_quantitative/` | Historical E2 design, verified inputs and packing estimates. |
| `nanochat_e2_archive/<job-id>/` | Immutable-by-convention historical E2 checkpoints, logs, tokenizer and hashes. |
| `nanochat_comparison/raw/` | Copies of original logs, evaluation records and checkpoint metadata. |
| `nanochat_comparison/processed/` | Regenerable comparison tables and mixture report. |
| `nanochat_comparison/figures/` | Generated figures. |
| `nanochat_comparison/mixture_analysis/` | Independent prepared data and tokenizer for the four historical mixture reconstructions. |

The initializer deliberately does not create empty tokenizer folders, dataset-source folders, or checkpoint tags that might be mistaken for prepared artifacts. Official tools create their own files. Existing personal storage layouts do not need to be moved. For new experiments, agree on descriptive roots and unique run IDs rather than overwriting E2 archives. Final reproducibility requires a separate fresh `NANOCHAT_BASE_DIR` and the official full runner.

## File meanings
- `data/sft/<source>/{train.jsonl,val.jsonl,manifest.json}`: prepared source and its official provenance; treat as read-only during analysis.
- `tokenizer/{tokenizer.pkl,token_bytes.pt}`: the exact tokenizer inputs used by a run, not arbitrary replacements.
- `task_data/` and `sft_mix_stats_cache/`: download and analysis caches; regenerable when inputs and code are known.
- `model_*.pt`, `optim_*.pt`, `meta_*.json`: checkpoint weights, optimizer state and lineage metadata; preserve original versions.
- `raw/`: source evidence, not output of analysis scripts. `processed/` and `figures/`: derived outputs; archive report-used versions.

The official Nanochat environment variable is `NANOCHAT_BASE_DIR`. The E2 exploratory tools may use `NANOCHAT_ANALYSIS_DIR`; the three comparison scripts use `--comparison-dir`. These variables are not interchangeable. Consult repository `docs/comparison_workflow.md` for the historical comparison and the course handout for required final execution. Never run exploratory preparation against shared production inputs. Do not add the sibling storage to Git or alter the official storage resolver.
