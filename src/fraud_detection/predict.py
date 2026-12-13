"""Score new transactions with a saved model bundle."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .persistence import list_bundles, load_bundle


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Score a CSV of transactions.")
    parser.add_argument("input", type=Path, help="CSV with Time, V1..V28 and Amount columns.")
    parser.add_argument(
        "--model", type=Path, help="Bundle (.joblib). Defaults to the newest in models/."
    )
    parser.add_argument("--output", type=Path, default=Path("predictions.csv"))
    args = parser.parse_args(argv)

    model_path = args.model
    if model_path is None:
        from .config import MODELS_DIR

        bundles = list_bundles(MODELS_DIR)
        if not bundles:
            parser.error("No saved models found. Run `fraud-train` first or pass --model.")
        model_path = Path(bundles[0]["path"])

    bundle = load_bundle(model_path)
    result = bundle.predict(pd.read_csv(args.input))
    result.to_csv(args.output, index=False)
    flagged = int(result["is_fraud"].sum())
    print(
        f"Scored {len(result)} transactions with {model_path.name} "
        f"(threshold {bundle.threshold:.4f}): {flagged} flagged -> {args.output}"
    )


if __name__ == "__main__":
    main()
