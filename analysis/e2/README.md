## E2 — Code-oriented supervised fine-tuning

### Hypothesis

Replacing a substantial fraction of general conversational SFT data with diverse Python programming instructions improves coding performance at equal training compute, potentially introducing trade-offs in mathematical reasoning and general conversational capabilities.

### Experimental design

E2 starts from the same pretrained checkpoint as E0 (`d12_shared`, step 2520), using the same tokenizer, inherited optimizer state, model architecture, sequence length and batch configuration.

Baseline mixture:

`gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1`

Selected E2 mixture:

`gsm8k:4,mbpp:8,tinygsm:1,smoltalk:0.5,magicoder:0.67`

The GSM8K, MBPP and TinyGSM epoch weights are preserved. Half of the SmolTalk conversations are removed, and 25,315 Magicoder conversations are introduced.

### Candidate selection

Three Magicoder epoch weights were investigated using tokenization and best-fit packing simulations: 0.64, 0.67 and 0.71.

The selected weight of 0.67 produces an estimated natural training duration of 87 optimization steps, providing sufficient margin for an explicit 85-step training cap while minimizing unused data.

The selection was made before observing E2 validation performance.

### Quantitative findings

| Metric | E0 | E2 |
|---|---:|---:|
| Conversation instances | 98,968 | 101,283 |
| Conversation tokens | 43,671,653 | 44,509,931 |
| Supervised tokens | 32,854,278 | 28,652,150 |
| Supervision density | 75.2% | 64.4% |
| Estimated padding | 1.4% | 1.9% |
| Packed rows | 43,211 | 44,260 |
| Natural optimization steps | 85 | 87 |
| Target optimization steps | 85 | 85 |
| Magicoder token share | 0% | 38.8% |

### Compute matching

- Global batch size: 512 sequences.
- Device batch size: 32 sequences.
- Sequence length: 1,024.
- Gradient accumulation: 16 micro-batches.
- Target optimization steps: 85.
- Processed token positions: 44,564,480.
- Verified SFT compute per run: 3.44863 × 10¹⁶ FLOPs.
- Verified cumulative training compute per run: 1.05690 × 10¹⁸ FLOPs.

### Limitations

The reported dataset statistics describe the full configured mixture rather than the exact conversations consumed under the training cap.

E0 uses dataset-driven stopping (num_iterations=-1), whereas E2 and E2b use an explicit 85-step cap. The official SFT implementation computes progress differently under these stopping modes. The recorded LR multipliers differ during steps 43-84. Their sums are 62.63 for E0 and 63.19 for E2, a relative difference of approximately 0.89%. All 21 non-baseline runs match at logged precision. Comparisons against E0 therefore contain a potential optimization-schedule confound.

Matching training FLOPs does not match supervised-token counts. E2 trades some supervision quantity for greater programming specialization.

The official validation suite measures math and code performance but does not directly measure general conversational ability.

All three completed E2 checkpoint ledgers have been verified by the consolidated Phase 1 configuration and compute audit.

### Completed experimental results

Three E2 repetitions completed successfully and were evaluated
using the official validation suite.

| Run | Slurm job | Code (%) | Math (%) | Final score |
|---|---:|---:|---:|---:|
| e2_code | 5216083 | 11.30 | 1.43 | 6.36 |
| e2_code_run2 | 5325508 | 10.05 | 1.77 | 5.91 |
| e2_code_run3 | 5326159 | 10.55 | 2.11 | 6.33 |

Mean and sample standard deviation across three repetitions:

| Experiment | Code (%) | Math (%) | Final score |
|---|---:|---:|---:|
| E0 | 9.12 ± 1.28 | 3.40 ± 0.75 | 6.26 ± 0.43 |
| E2 | 10.63 ± 0.63 | 1.77 ± 0.34 | 6.20 ± 0.25 |

### Scientific interpretation

E2 increases mean code accuracy by approximately 1.51 percentage
points relative to E0, while reducing mathematics accuracy by
approximately 1.63 percentage points.

The original hypothesis is descriptively supported for coding
performance, but the improvement is accompanied by a substantial
mathematics trade-off. The overall score remains approximately
unchanged.

The E0 learning-rate discrepancy prevents attributing the entire
observed difference exclusively to the dataset mixture.

These results are descriptive: three repetitions do not establish
statistical significance or independence.

### Final compute accounting

Each run completed:

- 85 optimization steps.
- 44,564,480 processed token positions.
- 3.448630413361152e16 SFT FLOPs.
- 1.0569037913889178e18 cumulative training FLOPs.
- 35.23% utilization of the 3e18 FLOP submission budget.

Total SFT compute across the three E2 runs:
1.0345891240083456e17 FLOPs.

Shared pretraining must be counted only once when reporting
aggregate exploration expenditure.

### Results archives

Original experimental evidence:

- `/work/cs-433/team_mlck/results/e2_code/`
- `/work/cs-433/team_mlck/results/e2_code_run2/`
- `/work/cs-433/team_mlck/results/e2_code_run3/`

The original E2 archive was cross-checked against the verified
December 7 comparison snapshot. The later archives include
SHA-256 manifests.

Final checkpoints were preserved separately from the evidence
archives. Some copies are in personal storage; teammate access
must be verified separately.

### Reproducibility

Original dataset analysis and planning evidence:

- `analysis/e2/results/source_stats.txt`
- `analysis/e2/results/candidate_stats.txt`
- `analysis/e2/results/input_verification.txt`
- `analysis/e2/results/budget_plan.txt`

Run-specific source commits, training logs, evaluation outputs
and checkpoint metadata are preserved in the results archives.

See [the comparison analysis guide](../comparison/README.md)
for reproducing the consolidated statistics and figures without
retraining any model.

The original E2 run and later repetitions used different Python
environments and source commits. Full software-environment
equivalence and statistical independence are not established.
