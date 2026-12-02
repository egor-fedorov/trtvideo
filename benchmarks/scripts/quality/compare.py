"""Compare captures without turning the preprocessing diagnostic into a gate."""

import argparse
import json
import sys
from pathlib import Path

from benchmarks.scripts.quality.model_space import (
    ModelSpaceError,
    TensorThresholds,
    compare_inference_captures,
    compare_preprocessing_captures,
    validate_report_scope,
)
from benchmarks.scripts.quality.product_output import ProductOutputError, compare_product_outputs
from benchmarks.scripts.workloads.manifest import find_clip_variant, load_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preprocessing", "inference", "product-output"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--variant", choices=("720p", "1080p"), default="1080p")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("/app"))
    args = parser.parse_args()
    try:
        manifest = load_manifest(args.manifest)
        if args.stage == "product-output":
            report = compare_product_outputs(
                args.reference,
                args.candidate,
                workload=manifest,
                variant=find_clip_variant(manifest, args.variant),
                root=args.root.resolve(),
                output_dir=args.output.parent,
            )
        else:
            contract = manifest["quality"]["model_space"]
            if args.stage == "inference":
                thresholds = TensorThresholds.from_dict(
                    contract["inference"]["output_thresholds"], stage="output"
                )
                report = compare_inference_captures(
                    args.reference, args.candidate, output_thresholds=thresholds
                )
            else:
                report = compare_preprocessing_captures(args.reference, args.candidate)
            report["contract_version"] = contract["contract_version"]
            validate_report_scope(
                report,
                workload_id=manifest["id"],
                variant=args.variant,
                frame_indices=contract["frame_indices"],
            )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
        )
    except (ModelSpaceError, ProductOutputError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(2)
    print(f"{args.stage} {report['status']}: {args.output}", file=sys.stderr)
    if report["status"] != ("complete" if args.stage == "preprocessing" else "valid"):
        sys.exit(2)


if __name__ == "__main__":
    main()
