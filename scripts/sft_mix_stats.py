"""
SFT mixture statistics: how many tokens a --mixture holds and how many chat_sft steps it lasts.
A team tool (new file, changes nothing official). Read-only: it never writes training data or checkpoints.

What it does, for each --mixture you give:
  1. tokenizes every conversation of every built SFT source once, exactly as chat_sft does
     (tokenizer.render_conversation, cut to max_seq_len + 1 tokens), and caches the lengths per source;
  2. rebuilds the mixture with tasks.registry.build_sft_mixture, i.e. the same epochs and the same shuffle (seed 42);
  3. replays chat_sft's best-fit packing (rows of max_seq_len + 1 tokens, buffer of 100 conversations, 1 rank)
     to count the rows, and from them the optimizer steps of one full pass over the mixture.

Run from the repo root, with NANOCHAT_BASE_DIR pointing at the folder holding the tokenizer and the built sources:

    python -m scripts.sft_mix_stats --mixture "gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1"
    python -m scripts.sft_mix_stats --mixture "gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
        --mixture "gsm8k:6,metamathqa:0.2,tinygsm_big:0.3,mbpp:4,smoltalk:0.5" --target-steps 85

The first mixture is the reference: every other one is compared to it. --target-steps is E0's real step count
(from E0's log): a mixture is fair at that cap only if one full pass lasts at least that many steps.
The step count is a replay of chat_sft's loader, so it can differ by about one step: check the reference
against E0's real log once.
"""

import os
import json
import math
import time
import argparse
from collections import defaultdict

from nanochat.common import get_base_dir
from nanochat.tokenizer import get_tokenizer
from nanochat.datapipe import fingerprints
from tasks.registry import build_sft_mixture, build_task, mixture_sources

parser = argparse.ArgumentParser(description="Tokens and chat_sft steps of SFT mixtures")
parser.add_argument("--mixture", action="append", required=True, help="an SFT mixture spec (repeatable; the first is the reference)")
parser.add_argument("--max-seq-len", type=int, default=1024, help="chat_sft sequence length (inherited from pretraining: 1024)")
parser.add_argument("--batch-size", type=int, default=512, help="sequences per optimizer step (chat_sft default: 524,288 / 1,024 = 512)")
parser.add_argument("--device-batch-size", type=int, default=32, help="sequences per micro-batch (as in runs/baseline.sh)")
parser.add_argument("--target-steps", type=int, default=None, help="E0's real number of SFT steps, to check each mixture against")
parser.add_argument("--no-cache", action="store_true", help="re-tokenize every source")
args = parser.parse_args()

ROW_CAPACITY = args.max_seq_len + 1  # chat_sft packs rows of max_seq_len + 1 tokens (inputs + shifted targets)
BUFFER_SIZE = 100                    # chat_sft's best-fit buffer
GRAD_ACCUM = args.batch_size // args.device_batch_size
TOKENS_PER_STEP = args.batch_size * args.max_seq_len
CACHE_DIR = os.path.join(get_base_dir(), "sft_mix_stats_cache")
tokenizer = get_tokenizer()

# -----------------------------------------------------------------------------
# Per-source token lengths (cached by source fingerprint and sequence length)

_lengths = {}

def source_lengths(name):
    """(lengths, supervised) per training conversation of a built SFT source, in file order."""
    if name in _lengths:
        return _lengths[name]
    fp = fingerprints([name], "sft")[name]
    path = os.path.join(CACHE_DIR, f"{name}_{fp[:16]}_{ROW_CAPACITY}.json")
    if not args.no_cache and os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
    else:
        train, _ = build_task(name)
        t0 = time.time()
        lengths, supervised = [], []
        for i in range(len(train)):
            ids, mask = tokenizer.render_conversation(train[i], max_tokens=ROW_CAPACITY)
            lengths.append(len(ids))
            supervised.append(int(sum(mask)))
        print(f"  tokenized {name}: {len(lengths):,} conversations in {time.time() - t0:.0f}s")
        data = {"lengths": lengths, "supervised": supervised}
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(path, "w") as f:
            json.dump(data, f)
    _lengths[name] = (data["lengths"], data["supervised"])
    return _lengths[name]

# -----------------------------------------------------------------------------
# Mixture layout, identical to tasks/registry.build_sft_mixture

def parse(spec):
    parts = []
    for part in spec.split(","):
        part = part.strip()
        name, _, epochs = part.rpartition(":")
        try:
            epochs = float(epochs)
        except ValueError:
            name, epochs = part, 1.0
        parts.append((name or part, epochs))
    return parts

def mixture_rows(spec):
    """(source name, row index in that source) of every conversation, in the order chat_sft reads them."""
    blocks = []  # (name, number of rows) in the order of build_sft_mixture's train_tasks
    for name, epochs in parse(spec):
        n = len(source_lengths(name)[0])
        full, frac = int(epochs), epochs - int(epochs)
        blocks += [(name, n)] * full
        if frac > 0:
            blocks.append((name, max(1, int(frac * n))))
    flat = [(name, i) for name, n in blocks for i in range(n)]
    mixture, _, _ = build_sft_mixture(spec)  # the real object: we only borrow its shuffle
    assert mixture.num_conversations == len(flat), "mixture layout differs from tasks/registry.py"
    return [flat[int(p)] for p in mixture.order]

# -----------------------------------------------------------------------------
# chat_sft's best-fit packing, replayed on lengths (1 rank)

def packed_rows(lengths):
    """Rows (each ROW_CAPACITY tokens, padding included) chat_sft fills before it has consumed every conversation."""
    n = len(lengths)
    buffer, cursor, consumed, rows = [], 0, 0, 0
    while consumed < n:
        used = 0
        while used < ROW_CAPACITY:
            while len(buffer) < BUFFER_SIZE:
                buffer.append(lengths[cursor])
                cursor = (cursor + 1) % n
            remaining = ROW_CAPACITY - used
            best, best_len = -1, 0
            for j, length in enumerate(buffer):
                if best_len < length <= remaining:
                    best, best_len = j, length
            if best < 0:
                break  # the rest of the row is padding
            buffer.pop(best)
            used += best_len
            consumed += 1
        rows += 1
    return rows

def steps_of(rows):
    """Optimizer steps of chat_sft's loop: it stops at the top of the step after the micro-batch that ends the pass."""
    micro_batches = math.ceil(rows / args.device_batch_size)
    return math.ceil((micro_batches - 1) / GRAD_ACCUM)

# -----------------------------------------------------------------------------

def analyse(spec):
    order = mixture_rows(spec)
    lengths, tokens, supervised, convs = [], defaultdict(int), defaultdict(int), defaultdict(int)
    for name, i in order:
        L, S = source_lengths(name)
        lengths.append(L[i])
        tokens[name] += L[i]
        supervised[name] += S[i]
        convs[name] += 1
    rows = packed_rows(lengths)
    steps = steps_of(rows)
    total = sum(tokens.values())
    return {"spec": spec, "convs": convs, "tokens": tokens, "supervised": supervised, "total": total,
            "rows": rows, "steps": steps, "padding": 1 - total / (rows * ROW_CAPACITY)}

print(f"NANOCHAT_BASE_DIR={get_base_dir()} | rows of {ROW_CAPACITY} tokens, {args.batch_size} per step "
      f"({TOKENS_PER_STEP:,} tokens), micro-batches of {args.device_batch_size}")
for name in sorted({n for spec in args.mixture for n in mixture_sources(spec)}):
    source_lengths(name)

results = [analyse(spec) for spec in args.mixture]
ref = results[0]
for k, r in enumerate(results):
    tag = "REFERENCE" if k == 0 else f"mixture {k}"
    print(f"\n=== {tag}: {r['spec']}")
    print(f"  {'source':14s} {'convs':>9s} {'tokens':>12s} {'share':>7s} {'supervised':>12s} {'tok/conv':>9s}")
    for name in r["tokens"]:
        t = r["tokens"][name]
        print(f"  {name:14s} {r['convs'][name]:9,d} {t:12,d} {100 * t / r['total']:6.1f}% "
              f"{r['supervised'][name]:12,d} {t / r['convs'][name]:9.0f}")
    print(f"  {'total':14s} {sum(r['convs'].values()):9,d} {r['total']:12,d} {'':7s} {sum(r['supervised'].values()):12,d}")
    print(f"  packed rows: {r['rows']:,} ({100 * r['padding']:.1f}% padding) -> one full pass = {r['steps']} steps")
    if k > 0:
        print(f"  vs reference: {r['total'] / ref['total']:.2f}x the tokens, {r['steps']} vs {ref['steps']} steps")
    target = args.target_steps or ref["steps"]
    if r["steps"] >= target:
        frac = target / r["steps"]
        print(f"  OK for --num-iterations={target}: the run sees ~{100 * frac:.0f}% of this mixture, "
              f"same shares (the mixture is shuffled)")
    else:
        print(f"  TOO SMALL for --num-iterations={target}: it ends after {r['steps']} steps. "
              f"Raise the epochs by at least {target / max(r['steps'], 1):.2f}x")
if args.target_steps is not None:
    print(f"\nReference estimate: {ref['steps']} steps vs the real E0 run: {args.target_steps} steps "
          f"({'match' if abs(ref['steps'] - args.target_steps) <= 1 else 'check: the replay differs from the real run'})")