#!/usr/bin/env python3
"""Convert sft_mix_stats.py text output to one auditable, wide comparison CSV.
Uses only the standard library. Counts describe full constructed mixtures,
not measured training exposure. Existing CSVs require --overwrite.
"""
import argparse
import csv
import math
import re
from pathlib import Path

RECIPES = {
    'E0': 'gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1',
    'E1': 'gsm8k:4,mbpp:8,tinygsm:1,metamathqa:0.63',
    'E1b': 'gsm8k:4,mbpp:8,tinygsm:1,metamathqa:0.5,smoltalk:0.3',
    'E2': 'gsm8k:4,mbpp:8,tinygsm:1,smoltalk:0.5,magicoder:0.67',
    'E2b': 'gsm8k:0.5,mbpp:17,tinygsm:0.4,magicoder:1.45,smoltalk:0.05',
    'E3': 'gsm8k:4,mbpp:8,tinygsm:1,metamathqa:0.45,magicoder:0.4',
    'E4': 'gsm8k:4,mbpp:8,tinygsm_big:0.8',
    'E5': 'gsm8k:4,mbpp:8,tinygsm_big:0.5,metamathqa:0.3',
}
SOURCES = (
    'gsm8k', 'mbpp', 'tinygsm', 'tinygsm_big',
    'smoltalk', 'metamathqa', 'magicoder',
)
EXPECTED_COUNTS = {
    'E0': 98968,
    'E1': 199889,
    'E1b': 183372,
    'E2': 101283,
    'E2b': 76618,
    'E3': 173025,
    'E4': 191968,
    'E5': 201930,
}
HISTORICAL = {'E0': (43671653, 32854278, 43211, 85),
              'E2': (44509931, 28652150, 44260, 87)}
# Recorded simulation totals:
# rendered tokens, supervised tokens, packed rows, natural steps.
RECORDED_REPLAY = {
    'E2b': (42923116, 22698712, 44107, 87),
    'E3':  (44771543, 29029459, 44920, 88),
    'E4':  (44421087, 30909738, 44650, 88),
    'E5':  (45715221, 31839624, 45902, 90),
}

ACTUAL_STEPS = 85  # Verified from all 24 training logs.


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value):
    return int(value.replace(',', ''))


def parse_report(text, expected_groups=None):
    if expected_groups is None:
        expected_groups = tuple(RECIPES)

    selected = {
        RECIPES[group]: group
        for group in expected_groups
    }
    header = re.search(r'rows of (\d+) tokens, (\d+) per step\s*\(([\d,]+) tokens\), micro-batches of (\d+)', text)
    require(header is not None, 'Missing analysis environment header')
    capacity, batch, positions, micro = map(integer, header.groups())
    require((capacity, batch, positions, micro) == (1025, 512, 524288, 32), 'Unexpected packing configuration')
    blocks = re.split(r'^=== (?:REFERENCE|mixture \d+):\s*([^\n]+)\n', text, flags=re.M)
    require(
        len(blocks) >= 3 and len(blocks) % 2 == 1,
        'Invalid mixture report structure'
    )
    parsed = {}
    for spec, body in zip(blocks[1::2], blocks[2::2]):
        spec = spec.strip()
        if spec not in selected:
            continue
        group = selected[spec]
        require(group not in parsed, f'Duplicate recipe: {group}')
        epochs = {part.split(':')[0]: float(part.split(':')[1]) for part in spec.split(',')}
        source_rows = {}
        for line in body.splitlines():
            fields = line.split()
            if fields and fields[0] in SOURCES:
                require(len(fields) == 6, f'Invalid source row: {line}')
                name = fields[0]
                require(name not in source_rows, f'{group}: duplicate source {name}')
                c, t, s = map(integer, (fields[1], fields[2], fields[4]))
                require(0 < c <= t and 0 <= s <= t, f'{group}: invalid source counts')
                source_rows[name] = (c, t, s)
        require(set(source_rows) == set(epochs), f'{group}: source rows do not match recipe')
        total = re.search(r'^\s*total\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)\s*$', body, re.M)
        packing = re.search(r'packed rows: ([\d,]+) \(([\d.]+)% padding\) -> one full pass = (\d+) steps', body)
        require(total is not None and packing is not None, f'{group}: incomplete summary')
        c,t,s = map(integer,total.groups())
        rows, logged_padding, natural = integer(packing[1]), float(packing[2]), int(packing[3])
        require((c,t,s) == tuple(sum(v[i] for v in source_rows.values()) for i in range(3)), f'{group}: source sums disagree with totals')
        require(c == EXPECTED_COUNTS[group], f'{group}: conversation count differs from training logs')
        if group in HISTORICAL:
            require((t,s,rows,natural) == HISTORICAL[group], f'{group}: historical reconstruction mismatch')

        if group in RECORDED_REPLAY:
            require(
                (t,s,rows,natural) == RECORDED_REPLAY[group],
                f'{group}: recorded simulation totals mismatch'
            )
        padding = 100*(1-t/(rows*capacity))
        require(abs(padding-logged_padding) <= 0.051, f'{group}: padding summary mismatch')
        require(natural == math.ceil((math.ceil(rows/micro)-1)/(batch//micro)), f'{group}: replay step count mismatch')
        record = dict(experiment=group, mixture=spec, full_mixture_conversations=c,
                      full_mixture_tokens=t, full_mixture_supervised_tokens=s,
                      supervision_density_pct=round(100*s/t,6), mean_tokens_per_conversation=round(t/c,6),
                      replay_packed_rows=rows, replay_padding_estimate_pct=round(padding,6),
                      replay_natural_steps=natural, actual_training_steps=ACTUAL_STEPS,
                      actual_training_token_positions=ACTUAL_STEPS*positions,
                      step_ratio_pct=round(100*ACTUAL_STEPS/natural,6),
                      historical_reconstruction_check='matched' if group in HISTORICAL else 'not available',
                      historical_dataset_provenance='not independently re-audited here')
        for name in SOURCES:
            nc, nt, ns = source_rows.get(name, (0,0,0))
            record.update({f'{name}_epochs':epochs.get(name,0), f'{name}_conversations':nc,
                           f'{name}_tokens':nt, f'{name}_supervised_tokens':ns,
                           f'{name}_token_share_pct':round(100*nt/t,6),
                           f'{name}_supervision_density_pct':round(100*ns/nt,6) if nt else ''})
        parsed[group] = record
    require(
        set(parsed) == set(expected_groups),
        'Missing expected mixture'
    )
    return [
        parsed[group]
        for group in RECIPES
        if group in expected_groups
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--comparison-dir', type=Path, required=True)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    processed = args.comparison_dir / 'processed'
    output = processed / 'mixture_comparison.csv'

    reports = {
        'processed/mixture_stats.txt': ('E0', 'E1', 'E1b', 'E2'),
        'raw/mixture_stats/mixstats_e2b.txt': ('E2b',),
        'raw/mixture_stats/mixstats_e3_5262183.log': ('E3',),
        'raw/mixture_stats/mixstats_e4_5262850.log': ('E4',),
        'raw/mixture_stats/mixstats_e5_5263072.log': ('E5',),
    }

    records = []

    for relative_path, expected_groups in reports.items():
        source = args.comparison_dir / relative_path

        parsed = parse_report(
            source.read_text(encoding='utf-8'),
            expected_groups
        )

        for record in parsed:
            record['simulation_source'] = relative_path
            records.append(record)

    require(
        len(records) == len(RECIPES)
        and {r['experiment'] for r in records} == set(RECIPES),
        'Incomplete or duplicate configurations'
    )

    with (processed / 'configuration_comparison.csv').open(
        encoding='utf-8'
    ) as stream:
        configs = list(csv.DictReader(stream))

    require(len(configs) == 24, 'Expected 24 training records')

    for record in records:
        group = record['experiment']

        runs = [
            r for r in configs
            if r['experiment'] == group
        ]

        require(len(runs) == 3, f'{group}: expected three runs')

        for run in runs:
            require(
                run['mixture'] == record['mixture'],
                f"{run['run']}: recipe mismatch"
            )
            require(
                int(run['conversation_instances'])
                == record['full_mixture_conversations'],
                f"{run['run']}: conversation count mismatch"
            )
            require(
                int(run['completed_steps']) == ACTUAL_STEPS,
                f"{run['run']}: step count mismatch"
            )
            require(
                int(run['positions_per_step']) * ACTUAL_STEPS
                == record['actual_training_token_positions'],
                f"{run['run']}: training token positions mismatch"
            )
    with output.open('w' if args.overwrite else 'x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"{'Experiment':12s} {'Conversations':>14s} {'Tokens':>13s} {'Supervised':>13s} {'Density':>9s}")
    for r in records:
        print(f"{r['experiment']:12s} {r['full_mixture_conversations']:14,d} {r['full_mixture_tokens']:13,d} {r['full_mixture_supervised_tokens']:13,d} {r['supervision_density_pct']:8.2f}%")
    print(f'Wrote: {output}')
    print('E0/E2 historical totals and new recorded simulation totals matched. All 24 training records checked.')
    print('Step ratio and padding are replay estimates, not exact historical coverage or supervision.')

if __name__ == '__main__':
    main()