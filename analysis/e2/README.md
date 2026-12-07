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
- Expected SFT compute: 3.44863 × 10¹⁶ FLOPs.
- Expected cumulative training compute: 1.05690 × 10¹⁸ FLOPs.

### Limitations

The reported dataset statistics describe the full configured mixture rather than the exact conversations consumed under the training cap.

E2 uses an explicit iteration cap, whereas E0 uses automatic stopping. This may introduce differences in learning-rate trajectories.

Matching training FLOPs does not match supervised-token counts. E2 trades some supervision quantity for greater programming specialization.

The official validation suite measures math and code performance but does not directly measure general conversational ability.

Actual compute matching must be confirmed from the completed E2 checkpoint ledger.