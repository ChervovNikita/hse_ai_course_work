"""ML subprocess: train one immutable catalog snapshot without access to the job table."""

import argparse
import json
import re
import sys
from pathlib import Path

from .export_part_a import ExperimentConfig, export


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    request = json.load(sys.stdin)
    experiment_id = request["id"]
    if not re.fullmatch(r"SERVICE[1-9][0-9]*", experiment_id):
        parser.error("Expected a SERVICE experiment ID")
    config = request["training_config"]
    recipe = ExperimentConfig(
        id=experiment_id,
        origin_id=request["origin_id"],
        platform=request["platform"],
        features=config["features"],
        model=config["model"],
        imbalance=config["imbalance"],
        filters=config["filters"],
        decode=config["decoding"],
        published_metrics={},
    )
    metrics = export([recipe], args.output_dir, overwrite=True, publish=False)
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics[experiment_id], allow_nan=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
