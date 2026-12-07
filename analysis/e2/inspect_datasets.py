"""
E2 : exploratory SFT dataset inspection.

Provides qualitative inspection of the prepared SFT datasets generated
by the official Nanochat data preparation pipeline.

For a selected dataset, the script:
    - Loads the prepared training conversations.
    - Randomly selects a specified number of conversations.
    - Prints the selected conversations in human-readable JSON format.

Sampling is reproducible through a configurable random seed.

The script is read-only with respect to the prepared datasets.
It does not modify training conversations, validation data,
manifests, or protected project files.

Usage:
    python -m analysis.e2.inspect_datasets magicoder
    python -m analysis.e2.inspect_datasets magicoder --samples 10
    python -m analysis.e2.inspect_datasets tinygsm --samples 20 --seed 42

Environment variables:
    NANOCHAT_ANALYSIS_DIR:
        Optional override of the exploratory storage directory.

Output:
    Dataset information and randomly selected training conversations,
    written to standard output.

Limitations:
    - The entire prepared training dataset is loaded into memory.
    - Sampling is restricted to the prepared training subset and
      does not guarantee representativeness of the original dataset.
    - No tokenization or token-level statistics are performed.
    - Conversation quality and correctness are not automatically assessed.
"""

import argparse
import json
import os
import random
from pathlib import Path


# -----------------------------------------------------------------------------
# Path configuration
# -----------------------------------------------------------------------------

# Locate the repository root independently of the working directory.
# Expected location: repository/analysis/e2/inspect_datasets.py
REPO_ROOT = Path(__file__).resolve().parents[2]

# Locate the isolated exploratory storage directory.
# Allow an environment variable to override the default location.
BASE_DIR = Path(
    os.environ.get(
        "NANOCHAT_ANALYSIS_DIR",
        REPO_ROOT.parent / "storage" / "nanochat_e2_analysis"
    )
).resolve()

# Directory containing the prepared SFT datasets.
SFT_DIR = BASE_DIR / "data" / "sft"


# -----------------------------------------------------------------------------
# Supported SFT sources
# -----------------------------------------------------------------------------

# Official SFT dataset names supported by the inspection interface.
SOURCES = [
    "magicoder",
    "mbpp",
    "tinygsm",
    "gsm8k",
    "metamathqa",
    "smoltalk",
]


# -----------------------------------------------------------------------------
# Dataset loading
# -----------------------------------------------------------------------------

def load_dataset(source):
    """
    Load the prepared training conversations of an SFT dataset.

    Parameters
    ----------
    source : str
        Name of the prepared SFT dataset source.

    Returns
    -------
    list of dict
        Training conversations parsed from the dataset's JSONL file.
        Empty lines are ignored.

    Raises
    ------
    FileNotFoundError
        If the prepared train.jsonl file does not exist.
    PermissionError
        If the dataset file cannot be accessed.
    json.JSONDecodeError
        If a non-empty line contains invalid JSON.

    Notes
    -----
    The dataset is opened in read-only mode.

    Only train.jsonl is accessed. Neither the source's val.jsonl
    nor the official evaluation suite is accessed.

    The entire dataset is loaded into memory, resulting in O(N)
    memory complexity with respect to the number of conversations,
    assuming comparable conversation lengths.

    This is suitable for small exploratory subsets but may require
    a streaming implementation for larger datasets.
    """

    # Construct the path to the prepared training dataset.
    path = SFT_DIR / source / "train.jsonl"

    # Read and deserialize each non-empty JSONL record.
    with path.open("r", encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


# -----------------------------------------------------------------------------
# Qualitative dataset inspection
# -----------------------------------------------------------------------------

def inspect_dataset(source, n_samples, seed):
    """
    Randomly sample and display prepared training conversations.

    Parameters
    ----------
    source : str
        Name of the prepared SFT dataset source.

    n_samples : int
        Requested number of conversations to inspect.
        Must be positive when called through the command-line interface.
        If larger than the dataset size, all available conversations
        are selected.

    seed : int
        Random seed controlling the reproducibility of sampling.

    Returns
    -------
    None
        Dataset information and selected conversations are printed
        to standard output.

    Raises
    ------
    FileNotFoundError
        If the prepared training dataset does not exist.
    PermissionError
        If the dataset file cannot be accessed.
    json.JSONDecodeError
        If the dataset contains invalid JSON.
    ValueError
        If a negative sample count is passed directly to the function.

    Notes
    -----
    Sampling is performed uniformly without replacement.

    A local random number generator is used so that sampling does
    not modify Python's global random state.

    Reproducibility requires the same seed, sample count, dataset
    contents, record ordering, and compatible Python implementation.

    The selected conversations are displayed without modifying
    the original dataset.
    """

    # Load the prepared training conversations into memory.
    dataset = load_dataset(source)

    # Display general information about the selected dataset.
    print(f"Dataset: {source}")
    print(f"Training examples: {len(dataset)}")
    print(f"Sampling seed: {seed}")

    # Initialize an independent, seeded random number generator.
    rng = random.Random(seed)

    # Sample unique dataset indices without replacement.
    # Limit the sample count to the number of available conversations.
    indices = rng.sample(
        range(len(dataset)),
        min(n_samples, len(dataset))
    )

    # Display each selected conversation.
    for index in indices:

        # Separate examples for improved readability.
        print("\n" + "=" * 70)
        print(f"Example {index}")
        print("=" * 70)

        # Serialize the conversation into human-readable JSON.
        # Preserve Unicode characters and indent nested structures.
        print(json.dumps(
            dataset[index],
            indent=2,
            ensure_ascii=False
        ))


# -----------------------------------------------------------------------------
# Command-line interface
# -----------------------------------------------------------------------------

if __name__ == "__main__":

    # Initialize the command-line argument parser.
    parser = argparse.ArgumentParser()

    # Required positional argument: dataset source.
    # Restrict the input to supported SFT datasets.
    parser.add_argument("source", choices=SOURCES)

    # Optional argument: number of conversations to inspect.
    parser.add_argument("--samples", type=int, default=10)

    # Optional argument: random seed used for sampling.
    parser.add_argument("--seed", type=int, default=42)

    # Parse the supplied command-line arguments.
    args = parser.parse_args()

    # Reject invalid sample counts before loading the dataset.
    if args.samples < 1:
        parser.error("--samples must be positive")

    # Execute the qualitative inspection.
    inspect_dataset(
        args.source,
        args.samples,
        args.seed
    )
