"""
Compare pretrained (base) models on the SAME held-out text, per domain (role C, Phase 2).

The "Validation bpb" printed during pretraining is measured on the validation split of each
run's OWN mixture, so it cannot be compared across mixtures (a web-only model is scored on web
text only). This script scores every model on the validation split of each domain separately:
web (fineweb10), math (finemath12) and code (codeparrot10). These splits were held out by the
data pipeline, so no model trained on them. Lower bpb (bits per byte) = better prediction.

Usage (Kuma GPU node, NANOCHAT_BASE_DIR pointing to the Phase 2 folder):

    python -m analysis.pretrain.domain_bpb --models base:d12_shared base:d12_p2_web base:d12_p2_mix \
        --out results/analysis_p2/domain_bpb.csv

A model spec may include a step (base:d12_p2_mix:3000) to follow a run's progress.
Caveat: d12_shared trained on the 4-file "fineweb" source, whose training documents can overlap
fineweb10's validation split, so its web bpb may be slightly optimistic (it is a reference only).
"""

import argparse
import csv
import os

import torch

from nanochat.checkpoint_manager import load_model_spec
from nanochat.common import autodetect_device_type, compute_init
from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit
from nanochat.loss_eval import evaluate_bpb
from nanochat.tokenizer import get_token_bytes

DOMAINS = {"web": "fineweb10", "math": "finemath12", "code": "codeparrot10"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", required=True, help="model specs, e.g. base:d12_p2_mix")
    parser.add_argument("--eval-tokens", type=int, default=20 * 524288, help="tokens per domain (same as pretraining eval)")
    parser.add_argument("--device-batch-size", type=int, default=32)
    parser.add_argument("--out", default="results/analysis_p2/domain_bpb.csv")
    args = parser.parse_args()

    _, _, _, _, device = compute_init(autodetect_device_type())
    token_bytes = get_token_bytes(device=device)
    rows = []
    for spec in args.models:
        model, tokenizer, meta = load_model_spec(spec, device, phase="eval")
        seq_len = model.config.sequence_len
        steps = args.eval_tokens // (args.device_batch_size * seq_len)
        row = {"model": spec, "step": meta.get("step", "")}
        for domain, source in DOMAINS.items():
            # every model sees exactly the same batches: the loader is deterministic for the val split
            loader = tokenizing_distributed_data_loader_bos_bestfit(
                tokenizer, args.device_batch_size, seq_len, split="val", mixture=[(source, 1.0)], device=device)
            row[domain] = evaluate_bpb(model, loader, steps, token_bytes)
            print(f"{spec:28s} {domain:5s} ({source}): {row[domain]:.4f} bpb", flush=True)
        rows.append(row)
        del model
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "step"] + list(DOMAINS))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nbits per byte on held-out text (lower = better), written to {args.out}")
    print(f"{'model':28s}" + "".join(f"{d:>8s}" for d in DOMAINS))
    for r in rows:
        print(f"{r['model']:28s}" + "".join(f"{r[d]:8.4f}" for d in DOMAINS))


if __name__ == "__main__":
    main()
