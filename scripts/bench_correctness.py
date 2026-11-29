"""CLI runner for CUDA kernel vs PyTorch correctness verification."""

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for CUDA vs PyTorch correctness checks."""
    parser = argparse.ArgumentParser(description="Verify CUDA kernel numerical parity vs PyTorch baselines")
    parser.add_argument("--quick", action="store_true", help="Run reduced shapes for quick smoke verification")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output-json", type=str, default=None)
    return parser


def _flatten_metrics(suite_res: dict) -> list:
    rows = []
    suite_name = suite_res["suite"]
    for key, val in suite_res.items():
        if isinstance(val, dict) and "cos_sim" in val:
            rows.append((suite_name, key, val))
        elif isinstance(val, dict):
            for sub_k, sub_v in val.items():
                if isinstance(sub_v, dict) and "cos_sim" in sub_v:
                    rows.append((suite_name, f"{key}.{sub_k}", sub_v))
    return rows


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    import torch
    from tests.test_cuda_correctness import run_all_cuda_correctness

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("[ERROR] CUDA GPU is not available on this machine.", file=sys.stderr)
        return 1

    dev = torch.device(args.device)
    results = run_all_cuda_correctness(dev, quick=args.quick)

    header = f"{'Suite':<20} | {'Check':<24} | {'MaxErr':>9} | {'MeanErr':>9} | {'CosSim':>8} | {'Status':<6}"
    print("\n" + header)
    print("-" * len(header))

    all_passed = True
    for res in results:
        all_passed &= bool(res["passed"])
        for suite_name, check_name, metrics in _flatten_metrics(res):
            status = "PASS" if metrics["passed"] else "FAIL"
            print(
                f"{suite_name:<20} | {check_name:<24} | {metrics['max_abs_err']:>9.5f} | "
                f"{metrics['mean_abs_err']:>9.5f} | {metrics['cos_sim']:>8.5f} | {status:<6}"
            )

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"\nOverall Correctness: {'ALL PASSED' if all_passed else 'FAILED'}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
