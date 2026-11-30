"""CLI script to download and verify HuggingFace RefCOCO/+/g and COCO 2014 datasets."""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hybridris.utils.logging import get_default_data_dir, get_logger

logger = get_logger("hybridris.prepare_data")


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for HuggingFace dataset preparation."""
    parser = argparse.ArgumentParser(description="Prepare HuggingFace RefCOCO/+/g and COCO 2014 datasets")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--datasets", nargs="*", default=["refcoco", "refcoco+", "refcocog"])
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--hf-repo", type=str, default="CBG6682/HybridRIS")
    parser.add_argument("--no-captions", action="store_true")
    parser.add_argument("--no-images", action="store_true")
    parser.add_argument("--no-upload", action="store_true")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    from hybridris.data.collate import VarlenRISCollator
    from hybridris.data.hf_download import prepare_all_datasets
    from hybridris.data.refcoco import CLIPVarlenTokenizer, RefCOCODataset

    data_dir = args.data_dir or get_default_data_dir()
    logger.info("[Data 1/2] Preparing filtered datasets in %s...", data_dir)
    summary = prepare_all_datasets(
        data_dir=data_dir,
        include_captions=not args.no_captions,
        include_images=not args.no_images,
        max_images=args.max_images,
        datasets_list=tuple(args.datasets),
        hf_repo_id=args.hf_repo,
        push_to_hf=not args.no_upload,
    )
    logger.info("Dataset summary: %s", summary)

    if not args.no_images and summary.get("images_dir"):
        logger.info("[Data 2/2] Running DataLoader sanity check...")
        tok = CLIPVarlenTokenizer("RN50")
        sanity_ds = RefCOCODataset(
            images_dir=Path(summary["images_dir"]),
            datasets=("refcoco",),
            split="val",
            tokenizer=tok,
            grouped=True,
            is_train=False,
            return_orig_masks=True,
            max_samples=4,
        )
        if len(sanity_ds) >= 2:
            batch = VarlenRISCollator(include_padded=True, include_clip77=True)([sanity_ds[0], sanity_ds[1]])
            logger.info(
                "Sanity batch: images=%s packed=%s cu_self=%s cu_q_cross=%s masks=%s",
                tuple(batch["images"].shape),
                tuple(batch["input_ids_packed"].shape),
                batch["cu_seqlens_self"].tolist(),
                batch["cu_seqlens_q_cross"].tolist(),
                tuple(batch["masks"].shape),
            )
    return 0


if __name__ == "__main__":
    _rc = main()
    if _rc:
        raise SystemExit(_rc)
