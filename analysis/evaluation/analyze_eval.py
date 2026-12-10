"""
Analysis of official evaluation outputs (role C): score table + error categories.

Input: the per-problem files written by
    python -m scripts.evaluate --model sft:<tag> --save-outputs <tag>_outputs.jsonl
One file = one evaluated model run. Several runs of the same recipe (e.g. three E0 runs) are
grouped under one experiment name, so we can report mean +- standard deviation over runs.

Usage (from the repository root, on a laptop: CPU only, no GPU needed):

    python -m analysis.evaluation.analyze_eval \
        --run E0 results/official/e0_baseline_outputs.jsonl \
        --run E0 results/official/e0_rerun_outputs.jsonl \
        --run E0 results/official/e0_rerun2_outputs.jsonl \
        --out results/analysis --examples 2

What it produces:
  1. Score table: accuracy per subset, per family and final score, for every run, plus
     mean +- SD over the runs of each experiment.                       -> scores.md / scores.csv
  2. Error categories: why each wrong answer is wrong (see CATEGORIES). -> categories.md / categories.csv
  3. Every problem with its category, for your own digging.             -> records.jsonl
  4. Optionally (--examples N): N example outputs per subset and category, printed to the terminal.

Nothing here changes how the official score is computed: the 'correct' field comes straight from
scripts/evaluate.py. We only *re-run* code (in the course's sandbox) to find out *why* it failed.

Note on math: the official solver keeps only the final answer ("#### 42") of a math response, and
throws the reasoning away, so math categories can only look at the final number.
"""

import argparse
import ast
import csv
import json
import math
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from nanochat.execution import execute_code
from tasks.eval_suite import (CODE_MEMORY_BYTES, NUMBER_RE, aggregate_scores, build_program,
                              load_suite, parse_number)

SUBSETS = ["math/arithmetic", "math/gsm8k_easy", "code/python_math", "code/mbpp_easy"]

# Error categories, in the order they are checked. A wrong answer gets the FIRST one that applies.
CATEGORIES = {
    "math": [
        ("correct", "right answer"),
        ("no_number", "no number could be extracted from the response"),
        ("copied_number", "the answer is just a number copied from the question"),
        ("close", "wrong, but within 10% of the reference"),
        ("wrong_number", "any other wrong number"),
    ],
    "code": [
        ("correct", "passes all hidden tests"),
        ("over_allowance", "used too many tokens (counted as wrong by the evaluator)"),
        ("empty", "no code at all"),
        ("degenerate", "the output collapses into repeated lines or long runs of spaces"),
        ("syntax_error", "the code does not even parse as Python"),
        ("wrong_function", "parses, but does not define the required function"),
        ("undefined_name", "crashes on a name/attribute/import that does not exist (NameError, ...)"),
        ("wrong_signature", "the function takes a different number of arguments than the tests pass"),
        ("runtime_error", "crashes for another reason (TypeError, IndexError, ...)"),
        ("timeout", "runs too long (e.g. an infinite loop)"),
        ("wrong_result", "runs, but returns the wrong result (a test assertion fails)"),
    ],
}
UNDEFINED_ERRORS = {"NameError", "UnboundLocalError", "AttributeError", "ImportError", "ModuleNotFoundError"}

# -----------------------------------------------------------------------------
# Loading

def load_run(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run_name(path):
    """e0_rerun_outputs.jsonl -> e0_rerun; a file named outputs.jsonl takes its folder's name
    (results/e4_tinygsm_run2/outputs.jsonl -> e4_tinygsm_run2)."""
    name = os.path.basename(path)
    for suffix in (".jsonl", "_outputs"):
        name = name[: -len(suffix)] if name.endswith(suffix) else name
    if name == "outputs":
        name = os.path.basename(os.path.dirname(os.path.abspath(path)))
    return name

# -----------------------------------------------------------------------------
# Error categories

def is_degenerate(text):
    """A small model that 'gets stuck' repeats a line or emits long runs of spaces."""
    if re.search(r" {60,}", text):
        return True
    lines = [l.strip() for l in text.splitlines() if len(l.strip()) > 10]
    return bool(lines) and Counter(lines).most_common(1)[0][1] >= 4


def classify_math(item, rec):
    if rec["correct"]:
        return "correct", ""
    pred = parse_number(rec["extracted"])
    if pred is None:
        return "no_number", ""
    question_numbers = {parse_number(n) for n in NUMBER_RE.findall(item["question"])}
    if pred in question_numbers:
        return "copied_number", ""
    ref = parse_number(item["answer"])
    if ref is not None and abs(pred - ref) <= 0.1 * max(1.0, abs(ref)):
        return "close", ""
    return "wrong_number", ""


def classify_code(item, rec):
    """Returns (category, detail). detail = the exception line when the code crashes."""
    if rec["correct"]:
        return "correct", ""
    if rec.get("over_allowance"):
        return "over_allowance", ""
    code = rec["extracted"] or ""
    if not code.strip():
        return "empty", ""
    if is_degenerate(rec["output"] or ""):
        return "degenerate", ""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return "syntax_error", f"SyntaxError: {e.msg}"
    defined = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    if item["entry_point"] not in defined:
        return "wrong_function", f"defines {sorted(defined)}, expected {item['entry_point']}"
    # run it against the hidden tests in the sandbox, exactly as the evaluator assembles the program
    result = execute_code(build_program(item, code, item["test"]), timeout=10.0, maximum_memory_bytes=CODE_MEMORY_BYTES)
    if result.timeout:
        return "timeout", ""
    error = (result.error or "").strip()
    exception = error.split(":")[0].strip()
    if result.success:  # passes now but was marked wrong: should not happen, flag it
        return "wrong_result", "passes when re-run (check!)"
    if exception == "AssertionError":
        return "wrong_result", ""
    if exception in UNDEFINED_ERRORS:
        return "undefined_name", error[:120]
    if exception == "TypeError" and re.search(r"positional argument|unexpected keyword argument", error):
        return "wrong_signature", error[:120]
    return "runtime_error", error[:120]


def classify(items_by_id, records):
    """Adds 'category' and 'detail' to every record. Code is executed in parallel, with a cache."""
    cache = {}

    def work(rec):
        item = items_by_id[rec["id"]]
        if item["family"] == "math":
            return classify_math(item, rec)
        key = (rec["id"], rec["extracted"], rec["correct"], rec.get("over_allowance"))
        if key not in cache:
            cache[key] = classify_code(item, rec)
        return cache[key]

    with ThreadPoolExecutor(max_workers=8) as pool:
        for rec, (category, detail) in zip(records, pool.map(work, records)):
            rec["category"], rec["detail"] = category, detail

# -----------------------------------------------------------------------------
# Tables

def mean_sd(values):
    m = sum(values) / len(values)
    if len(values) < 2:
        return m, None
    return m, math.sqrt(sum((v - m) ** 2 for v in values) / (len(values) - 1))


def fmt(m, sd):
    return f"{m:.2f}" if sd is None else f"{m:.2f} ± {sd:.2f}"


def score_table(runs):
    """runs: list of (experiment, run, records). Returns markdown lines and csv rows."""
    cols = SUBSETS + ["family/math", "family/code", "final"]
    per_run = {}
    for exp, name, records in runs:
        s = aggregate_scores(records)
        row = {k: 100 * s["subsets"][k]["accuracy"] for k in SUBSETS if k in s["subsets"]}
        row["family/math"] = 100 * s["families"].get("math", 0.0)
        row["family/code"] = 100 * s["families"].get("code", 0.0)
        row["final"] = 100 * s["final_score"]
        per_run[(exp, name)] = row
    header = "| experiment | run | " + " | ".join(c.split("/")[-1] for c in cols) + " |"
    lines = [header, "|" + "---|" * (len(cols) + 2)]
    csv_rows = []
    for exp in dict.fromkeys(e for e, _, _ in runs):
        names = [n for e, n, _ in runs if e == exp]
        for n in names:
            row = per_run[(exp, n)]
            lines.append(f"| {exp} | {n} | " + " | ".join(f"{row[c]:.2f}" for c in cols) + " |")
            csv_rows.append({"experiment": exp, "run": n, **{c: round(row[c], 3) for c in cols}})
        if len(names) > 1:
            stats = {c: mean_sd([per_run[(exp, n)][c] for n in names]) for c in cols}
            lines.append(f"| **{exp}** | **mean ± SD ({len(names)} runs)** | "
                         + " | ".join(f"**{fmt(*stats[c])}**" for c in cols) + " |")
            csv_rows.append({"experiment": exp, "run": "mean", **{c: round(stats[c][0], 3) for c in cols}})
            csv_rows.append({"experiment": exp, "run": "sd", **{c: round(stats[c][1], 3) for c in cols}})
    return lines, csv_rows


def category_table(runs):
    """Mean share (%) of problems in each category, per experiment and subset (averaged over runs)."""
    lines, csv_rows = [], []
    for exp in dict.fromkeys(e for e, _, _ in runs):
        exp_runs = [records for e, _, records in runs if e == exp]
        for family in ("math", "code"):
            cats = [c for c, _ in CATEGORIES[family]]
            subsets = [s for s in SUBSETS if s.startswith(family)]
            lines += ["", f"**{exp}: {family}** (% of problems, mean over {len(exp_runs)} run(s))", "",
                      "| category | " + " | ".join(s.split("/")[1] for s in subsets) + " |",
                      "|---|" + "---|" * len(subsets)]
            for cat in cats:
                cells = []
                for s in subsets:
                    shares = []
                    for records in exp_runs:
                        sub = [r for r in records if f"{r['family']}/{r['subset']}" == s]
                        shares.append(100 * sum(r["category"] == cat for r in sub) / max(1, len(sub)))
                    m, sd = mean_sd(shares)
                    cells.append(fmt(m, sd))
                    csv_rows.append({"experiment": exp, "subset": s, "category": cat,
                                     "mean_pct": round(m, 3), "sd_pct": None if sd is None else round(sd, 3)})
                lines.append(f"| {cat} | " + " | ".join(cells) + " |")
    return lines, csv_rows


def print_examples(runs, items_by_id, n):
    """A few concrete outputs per subset and category, to read with your own eyes."""
    _, name, records = runs[0]
    print(f"\n=== Examples from run {name} ({n} per subset and category) ===")
    groups = defaultdict(list)
    for r in records:
        groups[(f"{r['family']}/{r['subset']}", r["category"])].append(r)
    for (subset, cat), recs in sorted(groups.items()):
        if cat == "correct":
            continue
        for r in recs[:n]:
            item = items_by_id[r["id"]]
            reference = item.get("answer", "(hidden tests)")
            print(f"\n--- {subset} | {cat} | {r['id']} | reference: {reference}")
            print("Q:", item["question"][:300].replace("\n", " "))
            print("A:", (r["output"] or "")[:400])
            if r["detail"]:
                print("detail:", r["detail"])


def write_csv(path, rows):
    if rows:
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", nargs=2, action="append", required=True, metavar=("EXPERIMENT", "OUTPUTS_JSONL"),
                        help="an experiment name and one outputs file; repeat for every run")
    parser.add_argument("--suite", default="data/val", help="the evaluation suite the outputs come from")
    parser.add_argument("--out", default="results/analysis", help="where to write the tables")
    parser.add_argument("--examples", type=int, default=0, help="print N example outputs per subset and category")
    args = parser.parse_args()

    items_by_id = {item["id"]: item for item in load_suite(args.suite)}
    runs = []
    for exp, path in args.run:
        records = load_run(path)
        missing = [r["id"] for r in records if r["id"] not in items_by_id]
        assert not missing, f"{path}: {len(missing)} problems are not in {args.suite}, e.g. {missing[:3]}"
        print(f"Classifying {path} ({len(records)} problems)...")
        classify(items_by_id, records)
        runs.append((exp, run_name(path), records))

    os.makedirs(args.out, exist_ok=True)
    score_lines, score_rows = score_table(runs)
    cat_lines, cat_rows = category_table(runs)
    legend = ["", "Categories (a wrong answer gets the first one that applies):"]
    for family, cats in CATEGORIES.items():
        legend += [f"- {family} / `{c}`: {d}" for c, d in cats]

    print("\n## Scores (accuracy in %)\n")
    print("\n".join(score_lines))
    print("\n## Error categories")
    print("\n".join(cat_lines + legend))

    with open(os.path.join(args.out, "scores.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(score_lines) + "\n")
    with open(os.path.join(args.out, "categories.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(cat_lines + legend) + "\n")
    write_csv(os.path.join(args.out, "scores.csv"), score_rows)
    write_csv(os.path.join(args.out, "categories.csv"), cat_rows)
    with open(os.path.join(args.out, "records.jsonl"), "w", encoding="utf-8") as f:
        for exp, name, records in runs:
            for r in records:
                f.write(json.dumps({"experiment": exp, "run": name, **r}) + "\n")
    print(f"\nWrote scores.md/.csv, categories.md/.csv and records.jsonl to {args.out}/")

    if args.examples:
        print_examples(runs, items_by_id, args.examples)


if __name__ == "__main__":
    main()
