## E2b — Aggressive code-oriented supervised fine-tuning

### Hypothesis

Increasing the proportion of code-oriented SFT data beyond E2 at fixed training compute improves programming performance, potentially at the expense of mathematical reasoning and general conversational capabilities.

### Experimental design

E2b starts from the same pretrained checkpoint as E0 and E2 (`d12_shared`, step 2520), using the same tokenizer, inherited optimizer state, model architecture, sequence length, batch configuration and SFT training budget.

Baseline mixture (E0):

`gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1`

E2 mixture:

`gsm8k:4,mbpp:8,tinygsm:1,smoltalk:0.5,magicoder:0.67`

Selected E2b mixture:

`gsm8k:0.5,mbpp:17,tinygsm:0.4,magicoder:1.45,smoltalk:0.05`

Unlike E2, E2b changes the GSM8K, MBPP and TinyGSM weights as well as those of SmolTalk and Magicoder. The allocation is based on the qualitative dataset assessments in `configs/experiments/e2b/design.md`.

| Source | E0 epochs | E2 epochs | E2b epochs | Motivation |
|---|---:|---:|---:|---|
| Magicoder | 0 | 0.67 | 1.45 | Prioritize diverse and relatively complex Python programming problems. |
| MBPP | 8 | 8 | 17 | Increase exposure to short Python function-writing tasks with explicit tests. |
| GSM8K | 4 | 4 | 0.5 | Reduce exposure to elementary mathematical reasoning while retaining some math supervision. |
| TinyGSM | 1 | 1 | 0.4 | Reduce repetitive elementary math problems while retaining Python-based problem solving. |
| SmolTalk | 1 | 0.5 | 0.05 | Reduce general conversational data while retaining a small allocation. |
| MetaMathQA | 0 | 0 | 0 | Remains excluded because the experiment prioritizes programming. |

The same prepared SFT datasets and tokenizer are reused. All 17 frozen SHA-256 input checks passed. The FineWeb manifest fingerprint matches the inherited pretraining ledger.

### Candidate selection

The GSM8K, MBPP, TinyGSM and SmolTalk epoch weights were fixed at 0.5, 17, 0.4 and 0.05, respectively. Seven Magicoder epoch weights were investigated using the same official tokenization and best-fit packing simulator (`scripts.sft_mix_stats`) as E2.

The E0 and E2 reference simulations reproduced their historical statistics. The E2b candidate results were:

| Magicoder epochs | Conversation tokens | Supervised tokens | Estimated padding | Packed rows | Natural optimization steps |
|---:|---:|---:|---:|---:|---:|
| 1.30 | 39,070,926 | 20,747,455 | 4.1% | 39,727 | 78 |
| 1.35 | 40,365,206 | 21,400,936 | 4.4% | 41,200 | 81 |
| 1.40 | 41,638,655 | 22,053,948 | 4.8% | 42,654 | 84 |
| **1.45** | **42,923,116** | **22,698,712** | **5.1%** | **44,107** | **87** |
| 1.50 | 44,217,222 | 23,351,382 | 5.3% | 45,575 | 89 |
| 1.55 | 45,501,175 | 24,005,737 | 5.7% | 47,053 | 92 |
| 2.35 | 66,153,110 | 34,399,918 | 8.5% | 70,498 | 138 |

The selected weight of 1.45 is the smallest tested weight that sustains the 85-step training cap. It produces an estimated natural training duration of 87 optimization steps, matching E2's selection criterion and allowing approximately 98% mixture coverage according to the simulator.

The initial candidate of 2.35 would sustain the training cap but would leave a substantial fraction of the configured mixture unused (approximately 62% coverage).

Candidate selection is based on packing feasibility and the stated hypothesis, not on E2b validation performance.

### Quantitative findings

| Metric | E0 | E2 | E2b |
|---|---:|---:|---:|
| Conversation instances | 98,968 | 101,283 | 76,618 |
| Conversation tokens | 43,671,653 | 44,509,931 | 42,923,116 |
| Supervised tokens | 32,854,278 | 28,652,150 | 22,698,712 |
| Supervision density | 75.2% | 64.4% | 52.9% |
| Estimated padding | 1.4% | 1.9% | 5.1% |
| Packed rows | 43,211 | 44,260 | 44,107 |
| Natural optimization steps | 85 | 87 | 87 |
| Target optimization steps | 85 | 85 | 85 |
| Magicoder token share | 0% | 38.8% | 87.1% |
| Code-source token share | 1.3% | 40.1% | 89.9% |
| Code-source supervised-token share | 1.1% | 31.6% | 86.2% |

Here, code-oriented sources are defined as Magicoder and MBPP. TinyGSM is classified as math-oriented despite containing Python solutions. Supervision density is the number of supervised tokens divided by the number of conversation tokens, excluding packing padding from the denominator.

The selected E2b mixture is composed as follows:

| Source | Conversation instances | Conversation tokens | Token share | Supervised tokens |
|---|---:|---:|---:|---:|
| Magicoder | 54,786 | 37,371,375 | 87.1% | 18,830,562 |
| MBPP | 7,582 | 1,213,120 | 2.8% | 734,128 |
| GSM8K | 3,550 | 633,790 | 1.5% | 373,326 |
| TinyGSM | 8,400 | 2,034,693 | 4.7% | 1,446,722 |
| SmolTalk | 2,300 | 1,670,138 | 3.9% | 1,313,974 |
| **Total** | **76,618** | **42,923,116** | **100%** | **22,698,712** |

Compared with E2, E2b increases the code-source token share from 40.1% to 89.9%, while reducing the full-mixture supervised-token count by approximately 20.8%. Estimated packing padding also increases from 1.9% to 5.1%.

### Compute matching

- Global batch size: 512 sequences.
- Device batch size: 32 sequences.
- Sequence length: 1,024.
- Gradient accumulation: 16 micro-batches on one GPU.
- Target optimization steps: 85.
- Expected processed token positions: 44,564,480.
- Inherited pretraining compute: 1.0224174872553062 × 10¹⁸ FLOPs.
- Expected SFT compute: 3.44863 × 10¹⁶ FLOPs.
- Expected cumulative training compute: 1.05690 × 10¹⁸ FLOPs.
- Expected training budget utilization: 35.23% of 3 × 10¹⁸ FLOPs.

The FineWeb, GSM8K, MBPP, TinyGSM, Magicoder and SmolTalk manifests declare zero data-selection FLOPs. The computational plan (`configs/plans/e2b.json`) therefore contains no additional data-selection compute.

The SHA-256 hashes of the pretrained model, metadata and optimizer state were verified against the original E2 run (Slurm job 5216083). All three hashes matched.

### Limitations

The reported dataset statistics describe the full configured mixture rather than the exact conversations and supervised tokens consumed under the training cap. The packing simulation estimates training duration and mixture coverage; it does not measure actual training or validation performance.

E0 uses dataset-driven stopping (num_iterations=-1), whereas E2 and E2b use an explicit 85-step cap. The official SFT implementation computes progress differently under these stopping modes. The recorded LR multipliers differ during steps 43-84. Their sums are 62.63 for E0 and 63.19 for E2, a relative difference of approximately 0.89%. All 21 non-baseline runs match at logged precision. Comparisons against E0 therefore contain a potential optimization-schedule confound.

Matching training FLOPs does not match supervised-token counts or packing efficiency. E2b trades some supervision quantity and packing efficiency for greater programming specialization.

Multiple dataset weights change simultaneously. The experiment measures the effect of the combined code-specialized recipe rather than isolating the contribution of any individual dataset.

MBPP contains only 446 unique prepared training conversations. Increasing its weight to 17 epochs increases repetition rather than diversity, introducing a potential overfitting risk. Magicoder also includes repeated examples beyond its first epoch.

The official validation suite measures math and code performance but does not directly measure general conversational ability.

All three E2b repetitions completed successfully. Their checkpoint metadata and compute ledgers have been verified. Recorded training controls match E2, including the learning-rate multipliers at logged precision.

### Reproducibility

- Experiment hypothesis and dataset assessments: `configs/experiments/e2b/design.md`
- Frozen input hashes: `configs/experiments/e2b/input_sha256.txt`
- Selected mixture: `configs/experiments/e2b/mixture.txt`
- Computational plan: `configs/plans/e2b.json`
- Budget estimate: `analysis/e2b/results/budget_plan.txt`
- Shared input verification: `analysis/e2b/results/input_verification.txt`
- Isolated input verification: `analysis/e2b/results/simulation_input_verification.txt`
- Historical source statistics: `analysis/e2b/results/source_stats.txt`
- Candidate simulations: `analysis/e2b/results/candidate_stats.txt`

### Completed experimental results

| Run | Slurm job | Code (%) | Math (%) | Final score |
|---|---:|---:|---:|---:|
| e2b_code | 5323698 | 6.00 | 2.11 | 4.06 |
| e2b_code_run2 | 5326654 | 5.00 | 2.11 | 3.56 |
| e2b_code_run3 | 5326655 | 6.00 | 1.77 | 3.89 |

All three runs completed the planned 85 optimization steps.

Mean and sample standard deviation across three repetitions:

| Experiment | Code (%) | Math (%) | Final score |
|---|---:|---:|---:|
| E2 | 10.63 ± 0.63 | 1.77 ± 0.34 | 6.20 ± 0.25 |
| E2b | 5.67 ± 0.58 | 2.00 ± 0.20 | 3.83 ± 0.25 |

Benchmark-level means:

| Benchmark | E2 (%) | E2b (%) |
|---|---:|---:|
| MBPP Easy | 1.10 | 0.00 |
| Python Math | 20.17 | 11.33 |
| Arithmetic | 1.50 | 1.50 |
| GSM8K Easy | 2.04 | 2.49 |

### Scientific interpretation

The original hypothesis is not supported by the observed results.

Increasing the MBPP and Magicoder rendered-token share from
40.1% to 89.9% reduces mean code accuracy by approximately
46.7% relative to E2. The mean final score decreases by
approximately 38.2%.

The deterioration in Python Math accounts for approximately
89% of the decline in code-family performance.

All three E2 final scores exceed all three E2b final scores.

Despite identical recorded training compute, E2b also has:

- Lower full-mixture supervision density: 52.88% versus 64.37%.
- Fewer full-mixture supervised tokens: 22.70M versus 28.65M.
- Higher estimated packing padding: 5.06% versus 1.89%.
- Greater repetition of MBPP and Magicoder training examples.

The simultaneous changes in dataset allocation, repetition,
supervision and packing prevent individual causal effects
from being isolated.

The results do not imply that code-oriented data is inherently
harmful. They demonstrate that this particular aggressive
specialization recipe performs worse under the studied conditions.

### Preliminary error analysis — first repetition only

The following analysis concerns the original E2b run
(job 5323698), compared with the original E2 run.
It must not be interpreted as aggregated evidence across
all three repetitions.

Of the 91 MBPP validation responses:

- 63 (69.23%) were syntactically valid.
- 28 (30.77%) were syntactically invalid.
- None passed the official evaluation.

A paired comparison with E2 identified one regression, no improvements and 90 problems that neither model solved.

Syntactic invalidity alone therefore cannot explain the observed failures.

The simultaneous changes in dataset allocation, supervision density, repetition and packing efficiency prevent individual causal effects from being isolated.

All error analysis was conducted after training for descriptive evaluation purposes. No validation examples or generated validation responses were incorporated into E2b training.

Detailed error classification across all six E2/E2b runs
remains pending.

### Final compute accounting

Per completed E2b run:

- Completed optimization steps: 85.
- Processed SFT token positions: 44,564,480.
- Actual SFT compute: 3.448630413361152e16 FLOPs.
- Cumulative training compute: 1.0569037913889178e18 FLOPs.
- Budget utilization: 35.23%.
- Declared data-selection FLOPs: 0.

Total SFT compute across the three E2b runs:
1.0345891240083456e17 FLOPs.

Combined SFT compute across all six E2/E2b runs:
2.0691782480166912e17 FLOPs.

### Results archives

- `/work/cs-433/team_mlck/results/e2b_code/`
- `/work/cs-433/team_mlck/results/e2b_code_run2/`
- `/work/cs-433/team_mlck/results/e2b_code_run3/`

All three evidence archive manifests passed SHA-256 verification.

Final checkpoints have been preserved separately. Some copies
are in personal storage, and durable teammate access remains
to be confirmed.

See [the comparison analysis guide](../comparison/README.md)
for the consolidated analysis and reproduction procedure.

Historical dataset provenance, exact software-environment
equivalence and statistical independence are not fully certified.
