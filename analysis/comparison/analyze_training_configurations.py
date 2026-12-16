#!/usr/bin/env python3
"""Audit recorded SFT training controls and compute; no GPU or extra packages.

Usage: python analyze_training_configurations.py --comparison-dir "$COMPARISON"
Reads raw/ only. Replaces its two generated CSVs in processed/ on success.
Blank fields mean evidence unavailable, never zero. Log LR multipliers are rounded.
"""
import argparse
import ast
import csv
import json
import math
import re
from pathlib import Path

if __package__:
    from .analyze_experiment_results import RUNS as EVAL_RUNS
else:
    from analyze_experiment_results import RUNS as EVAL_RUNS

RUNS = {
    group: list(runs)
    for group, runs in EVAL_RUNS.items()
}
LR_KEYS = ('embedding_lr', 'unembedding_lr', 'matrix_lr')
LOAD = re.compile(r'Loading model from (.+?/base_checkpoints/([^/\s]+)) with step (\d+)')
STEP = re.compile(r'^step\s+(\d+)\s+\([^)]+\)\s*\|\s*loss:\s*([\d.eE+-]+)\s*\|\s*lrm:\s*([\d.eE+-]+)', re.M)
NUMBER = r'[\d.eE+-]+'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def extract(pattern, text, cast=str):
    m = re.search(pattern, text, re.M)
    return cast(m.group(1)) if m else None


def same_number(a, b):
    return a is not None and b is not None and math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12)


def mixture(text):
    return {k: float(v) for k, v in (part.strip().split(':', 1) for part in text.split(','))}


def metadata_path(raw, run):
    candidates = [
        raw / 'checkpoint_metadata' / run / 'meta_000085.json',
        raw / run / 'metadata.json',
        raw / run / 'checkpoint_meta' / 'meta_000085.json',
    ]
    return next((p for p in candidates if p.is_file()), None)


def inspect(raw, group, run, parent, ref_eval):
    log_path = raw / run / 'train.log'
    log = log_path.read_text(encoding='utf-8', errors='replace')
    # e0_baseline/train.log also contains pretraining. Keep only the SFT
    # section starting at the last base-model load before its mixture line.
    mixtures = list(re.finditer(r'^Training mixture:\s*([\d,]+) rows:\s*(.+)$', log, re.M))
    if not mixtures:
        raise ValueError(f'{run}: no SFT mixture found')
    mix_match = mixtures[-1]
    loads = list(LOAD.finditer(log, 0, mix_match.start()))
    if not loads:
        raise ValueError(f'{run}: no parent load preceding mixture')
    load = loads[-1]
    sft_log = log[load.start():]
    entries = STEP.findall(sft_log)
    schedule = {int(s): float(lr) for s, _, lr in entries}
    steps = [int(s) for s, _, _ in entries]
    if not steps:
        raise ValueError(f'{run}: no SFT step lines found')
    last = max(steps)
    complete_schedule = last == 85 and steps == list(range(1, last + 1))
    last_loss = float(next(loss for s, loss, _ in reversed(entries) if int(s) == last))
    mix_pairs = re.findall(r'([\w-]+) x([\d.]+) \([\d,]+ rows\)', mix_match.group(2))
    if not mix_pairs:
        raise ValueError(f'{run}: cannot parse mixture')
    log_mix = {k: float(v) for k, v in mix_pairs}
    ev_path = raw / EVAL_RUNS[group][run]
    ev = read_json(ev_path)
    b = ev['budget']
    mp = metadata_path(raw, run)
    meta = read_json(mp) if mp else {}
    user = meta.get('user_config', {})
    parent_stage = parent['compute_ledger']['stages'][0]
    ledger = meta.get('compute_ledger', {})
    base_stages = [s for s in ledger.get('stages', []) if s.get('stage') == 'base_train']
    sft_stages = [s for s in ledger.get('stages', []) if s.get('stage') == 'sft']
    stage = sft_stages[-1] if sft_stages else {}
    batch = re.search(r'Total batch size ([\d,]+) => gradient accumulation steps: (\d+)', sft_log)
    positions = int(batch.group(1).replace(',', '')) if batch else None
    accum = int(batch.group(2)) if batch else None
    micro = extract(r'Using device_batch_size=(\d+)', sft_log, int)
    seq = meta.get('max_seq_len') or extract(r'Inherited max_seq_len=(\d+)', sft_log, int)
    global_batch = meta.get('batch_size') or extract(r'Inherited batch_size=(\d+)', sft_log, int)
    notes = []
    config = dict(experiment=group, run=run, log_source=str(log_path.relative_to(raw)),
                  metadata_source=str(mp.relative_to(raw)) if mp else '',
                  parent_path=load.group(1), parent_tag=load.group(2), parent_step=int(load.group(3)),
                  device_batch_size=micro, global_batch_size=global_batch, sequence_length=seq,
                  positions_per_step=positions, gradient_accumulation=accum,
                  optimizer_momentum_loaded='Loaded optimizer state from pretrained checkpoint' in sft_log,
                  completed_steps=last, final_logged_loss=last_loss, final_lrm=schedule[last],
                  full_step_log=complete_schedule, stopping_argument=user.get('num_iterations'),
                  conversation_instances=int(mix_match.group(1).replace(',', '')),
                  mixture=','.join(f'{k}:{v:g}' for k,v in log_mix.items()),
                  seed=user.get('seed'), historical_parent_weights_verified='not established by this script')
    for key in LR_KEYS:
        inherited = extract(r'Inherited ' + key + r'=(' + NUMBER + r')', sft_log, float)
        explicit = user.get(key)
        config[key] = inherited if inherited is not None else explicit
        config[key + '_source'] = 'training log' if inherited is not None else ('checkpoint user_config' if explicit is not None else 'unavailable')
        if inherited is not None and explicit is not None and not same_number(inherited, explicit):
            notes.append(key + ' log/metadata mismatch')
    # Prefer actual checkpoint architecture; absence does not imply a match.
    arch = meta.get('model_config', {})
    arch_source = 'checkpoint metadata' if arch else ''
    if not arch:
        literal = extract(r'Building model with config: (\{[^\n]+\})', sft_log)
        if literal:
            arch = ast.literal_eval(literal)
            arch_source = 'training log'
    config['architecture_source'] = arch_source
    for key in parent['model_config']:
        config[key] = arch.get(key)
    config['architecture_matches_parent'] = (arch == parent['model_config']) if arch else None
    for key in ('init_lr_frac', 'warmup_ratio', 'warmdown_ratio', 'final_lr_frac'):
        config[key] = user.get(key)
    config['final_val_bpb'] = meta.get('val_bpb')
    if config['final_val_bpb'] is None:
        config['final_val_bpb'] = extract(r'^Step ' + f'{last:05d}' + r' \| Validation bpb: (' + NUMBER + r')', sft_log, float)
    config['seed_status'] = 'recorded in checkpoint' if config['seed'] is not None else 'not established'
    config['parent_ledger_match'] = (base_stages == [parent_stage]) if ledger else None
    config['sft_uid'] = stage.get('uid')
    config['sft_data_fingerprints'] = json.dumps(stage.get('data', {}).get('sft'), sort_keys=True) if stage.get('data', {}).get('sft') is not None else ''
    if user.get('mixture') and mixture(user['mixture']) != log_mix:
        notes.append('mixture log/metadata mismatch')
    for key, actual, expected in [('parent tag', config['parent_tag'], parent_stage['model_tag']), ('parent step', config['parent_step'], parent['step']), ('steps', last, 85), ('positions/step', positions, parent['total_batch_size']), ('device batch', micro, parent['device_batch_size']), ('sequence length', seq, parent['max_seq_len']), ('global batch', global_batch, parent['batch_size']), ('final LR multiplier', schedule[last], 0.0)]:
        if actual != expected:
            notes.append(f'{key}: observed {actual!r}, expected {expected!r}')
    for key in LR_KEYS:
        if not same_number(config[key], parent['user_config'].get(key)):
            notes.append(key + ' differs from parent or missing')
    if not config['optimizer_momentum_loaded']:
        notes.append('optimizer loading not confirmed')
    if meta and meta.get('step') != last:
        notes.append('checkpoint step/log mismatch')
    if config['architecture_matches_parent'] is False or config['parent_ledger_match'] is False:
        notes.append('architecture or parent ledger mismatch')
    if ev['config'] != ref_eval['config'] or ev['suite'] != ref_eval['suite'] or ev['summary']['num_problems'] != ref_eval['summary']['num_problems'] or {k: v['n'] for k, v in ev['summary']['subsets'].items()} != {k: v['n'] for k, v in ref_eval['summary']['subsets'].items()}:
        notes.append('evaluation protocol mismatch')
    config['notes'] = '; '.join(notes)
    positions_total = last * positions if positions is not None else None
    ledger_checks = (len(base_stages) == 1 and len(sft_stages) == 1 and config['parent_ledger_match'] and
                     same_number(base_stages[0].get('flops'), b['pretrain_flops']) and
                     same_number(stage.get('flops'), b['sft_flops']) and
                     same_number(ledger.get('train_flops'), b['total_flops']) and
                     stage.get('step') == last and stage.get('tokens') == positions_total and
                     b['rl_flops'] == 0) if ledger else None
    compute = dict(experiment=group, run=run, evaluation_source=str(ev_path.relative_to(raw)),
                   metadata_source=config['metadata_source'], sft_steps=last,
                   positions_per_step=positions, sft_positions_from_log=positions_total,
                   sft_positions_from_ledger=stage.get('tokens'), pretrain_flops=b['pretrain_flops'],
                   sft_flops=b['sft_flops'], rl_flops=b['rl_flops'], data_flops_separate=b.get('data_flops'),
                   total_training_flops=b['total_flops'], budget_flops=b['budget_flops'],
                   budget_used_pct=100*b['fraction_of_budget'], within_budget=b['within_budget'],
                   evaluation_budget_matches_E0=b == ref_eval['budget'],
                   total_matches_training_stages=same_number(b['total_flops'], sum(b[k] for k in ('pretrain_flops','sft_flops','rl_flops'))),
                   ledger_verification='verified against metadata' if ledger_checks else ('mismatch: investigate' if ledger else 'pending: checkpoint metadata absent'))
    return config, compute, schedule


def write_csv(path, rows):
    # All rows share the same schema. Write to temporary file before replacing.
    tmp = path.with_suffix('.csv.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--comparison-dir', required=True, type=Path)
    args = parser.parse_args()
    raw = args.comparison_dir / 'raw'
    parent = read_json(raw / 'checkpoint_metadata/d12_shared/meta_002520.json')
    ref = read_json(raw / 'official/e0_baseline.json')
    records = [inspect(raw, group, run, parent, ref) for group, runs in RUNS.items() for run in runs]
    configs, computes, schedules = zip(*records)
    reference_index = next(
        i for i, config in enumerate(configs)
        if config['run'] == 'e2_code'
    )
    reference = schedules[reference_index]
    for config, schedule in zip(configs, schedules):
        full = config['full_step_log'] and configs[reference_index]['full_step_log']
        config['rounded_lrm_matches_E2'] = schedule == reference if full else None
        config['lrm_difference_steps'] = ','.join(str(s) for s in sorted(set(schedule) | set(reference)) if schedule.get(s) != reference.get(s)) if full else ''
    for group in RUNS:
        group_configs = [r for r in configs if r['experiment'] == group]
        same = all(mixture(r['mixture']) == mixture(group_configs[0]['mixture']) for r in group_configs)
        for r in group_configs:
            r['mixture_matches_group'] = same
    output = args.comparison_dir / 'processed'
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'configuration_comparison.csv', configs)
    write_csv(output / 'compute_comparison.csv', computes)
    print(f"{'Run':<21} {'Steps':>5} {'LR vs E2':>10} {'Ledger verification'}")
    for c, b in zip(configs, computes):
        print(f"{c['run']:<21} {c['completed_steps']:>5} {str(c['rounded_lrm_matches_E2']):>10} {b['ledger_verification']}")
        if c['notes']:
            print('  REVIEW:', c['notes'])
        if not b['evaluation_budget_matches_E0'] or not b['total_matches_training_stages'] or not b['within_budget']:
            print('  REVIEW: evaluation budget mismatch or invalid total')
    print('\nWrote:', output / 'configuration_comparison.csv')
    print('Wrote:', output / 'compute_comparison.csv')
    print('Blank fields / None = unverified. LR comparison uses rounded logged multipliers.')
    print('Historical hashes, independent seeds and course compliance are not certified here.')


if __name__ == '__main__':
    main()