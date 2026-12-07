
"""Verify the prepared datasets used for E2 quantitative analysis."""

import os
import json
import hashlib
from pathlib import Path

root = Path(os.environ["NANOCHAT_BASE_DIR"])

# Expected fingerprints from the team's experiments.
expected = {
    "gsm8k":     "041b5f20507a",
    "mbpp":      "b141a30b4cec",
    "tinygsm":   "43de51a8a38a",
    "smoltalk":  "68317451f44f",
    "magicoder": "bd343186f6f0",
}

for source, fingerprint in expected.items():
    directory = root / "data/sft" / source

    manifest = json.loads(
        (directory / "manifest.json").read_text()
    )

    # Verify the dataset identity.
    assert manifest["fingerprint"].startswith(fingerprint), (
        f"Fingerprint mismatch: {source}"
    )

    # Verify the integrity of each prepared file.
    for output in manifest["outputs"]:
        path = directory / output["file"]

        digest = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        assert digest == output["content_sha256"], (
            f"File integrity mismatch: {path}"
        )

    print(
        f"{source:12} "
        f"{manifest['counts']['train']:>7,} conversations"
        " | OK"
    )

# Verify tokenizer files exist.
for name in ["tokenizer.pkl", "token_bytes.pt"]:
    assert (root / "tokenizer" / name).is_file(), (
        f"Missing tokenizer file: {name}"
    )

print("\nAll input checks passed.")
