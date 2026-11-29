"""Automated HuggingFace dataset downloaders and leakage-safe image extraction."""

import json
import os
import shutil
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence, Set, Union

from hybridris.utils.logging import get_default_data_dir, get_logger

logger = get_logger(__name__)

# =========================================================================
# 1. HuggingFace Dataset Registry & Split Mapping
# =========================================================================
HF_REFCOCO_REPOS: Dict[str, str] = {
    "refcoco": "jxu124/refcoco",
    "refcoco+": "jxu124/refcocoplus",
    "refcocog": "jxu124/refcocog",
}

HF_COCO_REPO = "GAIA-URJC/COCO_2014"

HF_SPLIT_MAP: Dict[str, Dict[str, str]] = {
    "refcoco": {"train": "train", "val": "validation", "testA": "test", "testB": "testB"},
    "refcoco+": {"train": "train", "val": "validation", "testA": "test", "testB": "testB"},
    "refcocog": {"train": "train", "val": "validation", "test": "test"},
}

DATASET_ALIASES: Dict[str, str] = {
    "gref": "refcocog",
    "g-ref": "refcocog",
    "refcocoplus": "refcoco+",
}


def normalize_dataset_name(name: str) -> str:
    """Normalize dataset alias ('g-ref', 'refcocoplus', etc.) to canonical key."""
    key = name.strip().lower()
    key = DATASET_ALIASES.get(key, key)
    if key not in HF_REFCOCO_REPOS:
        raise ValueError(
            f"Unsupported dataset {name!r}; expected one of {list(HF_REFCOCO_REPOS.keys())}"
        )
    return key


def normalize_split_name(dataset_name: str, split: str) -> str:
    """Map canonical or raw HuggingFace split name to canonical split key."""
    ds = normalize_dataset_name(dataset_name)
    raw = split.strip()
    low = raw.lower()
    if raw in HF_SPLIT_MAP[ds]:
        return raw
    if low == "validation":
        return "val"
    if low in ("testa", "test_a"):
        return "testA"
    if low in ("testb", "test_b"):
        return "testB"
    if low in ("train", "val", "test"):
        if low in HF_SPLIT_MAP[ds]:
            return low
    raise ValueError(
        f"Unsupported split {split!r} for {ds}; expected one of {list(HF_SPLIT_MAP[ds].keys())}"
    )


def coco_train2014_filename(image_id: int) -> str:
    """Format standard COCO train2014 filename from integer image_id."""
    return f"COCO_train2014_{int(image_id):012d}.jpg"


def enable_hf_transfer() -> bool:
    """Enable Rust-backed hf_transfer accelerated downloads when available."""
    try:
        import hf_transfer  # noqa: F401

        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
        return True
    except ImportError:
        return False


# =========================================================================
# 2. RefCOCO / RefCOCO+ / RefCOCOg Parquet Loading & Leakage Set
# =========================================================================
def load_refcoco_hf_split(
    dataset_name: str,
    split: str,
    cache_dir: Optional[str] = None,
):
    """Load a RefCOCO family split from HuggingFace Parquet repositories."""
    from datasets import load_dataset

    ds_key = normalize_dataset_name(dataset_name)
    canon_split = normalize_split_name(ds_key, split)
    hf_split = HF_SPLIT_MAP[ds_key][canon_split]
    repo_id = HF_REFCOCO_REPOS[ds_key]
    return load_dataset(repo_id, split=hf_split, cache_dir=cache_dir)


def collect_eval_image_ids(
    data_dir: Optional[Union[str, Path]] = None,
    datasets_list: Sequence[str] = ("refcoco", "refcoco+", "refcocog"),
    cache_dir: Optional[str] = None,
    force_refresh: bool = False,
) -> Set[int]:
    """
    Collect all COCO image_ids appearing in any val/test split across all datasets.

    Unified training and Stage 1 COCO Captions must exclude these images to prevent
    cross-dataset data leakage.
    """
    cache_file = Path(data_dir) / "eval_image_ids.json" if data_dir is not None else None
    if cache_file is not None and cache_file.is_file() and not force_refresh:
        with open(cache_file, "r", encoding="utf-8") as f:
            return {int(x) for x in json.load(f)}

    eval_ids: Set[int] = set()
    for ds_name in datasets_list:
        ds_key = normalize_dataset_name(ds_name)
        for split_key in HF_SPLIT_MAP[ds_key]:
            if split_key == "train":
                continue
            hf_ds = load_refcoco_hf_split(ds_key, split_key, cache_dir=cache_dir)
            for img_id in hf_ds["image_id"]:
                eval_ids.add(int(img_id))

    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(sorted(eval_ids), f)

    logger.info("Collected %d unique eval image_ids across %s", len(eval_ids), list(datasets_list))
    return eval_ids


def collect_required_image_filenames(
    datasets_list: Sequence[str] = ("refcoco", "refcoco+", "refcocog"),
    cache_dir: Optional[str] = None,
) -> Set[str]:
    """Collect unique COCO train2014 filenames referenced across all splits."""
    filenames: Set[str] = set()
    for ds_name in datasets_list:
        ds_key = normalize_dataset_name(ds_name)
        for split_key in HF_SPLIT_MAP[ds_key]:
            hf_ds = load_refcoco_hf_split(ds_key, split_key, cache_dir=cache_dir)
            for img_id in hf_ds["image_id"]:
                filenames.add(coco_train2014_filename(int(img_id)))
    return filenames


# =========================================================================
# 3. Selective Extraction of COCO 2014 Captions & Images from HuggingFace
# =========================================================================
def prepare_coco_captions(
    data_dir: Union[str, Path],
    repo_id: str = HF_COCO_REPO,
) -> Path:
    """Download annotations_trainval2014.zip from HF and extract captions_train2014.json."""
    from huggingface_hub import hf_hub_download

    base_dir = Path(data_dir)
    target_json = base_dir / "annotations" / "captions_train2014.json"
    if target_json.is_file():
        return target_json

    enable_hf_transfer()
    target_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = base_dir / "_tmp_dl_captions"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        logger.info("Downloading COCO annotations_trainval2014.zip from %s...", repo_id)
        zip_path = hf_hub_download(
            repo_id=repo_id,
            filename="annotations_trainval2014.zip",
            repo_type="dataset",
            local_dir=str(tmp_dir),
            cache_dir=str(tmp_dir / "hf_cache"),
        )
        with zipfile.ZipFile(zip_path, "r") as zf:
            matches = [m for m in zf.namelist() if os.path.basename(m) == "captions_train2014.json"]
            if not matches:
                raise FileNotFoundError("captions_train2014.json not found inside annotations zip")
            with zf.open(matches[0], "r") as src, open(target_json, "wb") as dst:
                shutil.copyfileobj(src, dst)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    logger.info("Extracted %s", target_json)
    return target_json


def prepare_coco_images(
    data_dir: Union[str, Path],
    required_filenames: Optional[Iterable[str]] = None,
    max_images: Optional[int] = None,
    repo_id: str = HF_COCO_REPO,
    cache_dir: Optional[str] = None,
) -> Path:
    """
    Selectively extract only required RefCOCO images from COCO train2014.zip on HF.

    Removes the 13.5 GB archive immediately after selective extraction (~4.3 GB retained).
    """
    from huggingface_hub import hf_hub_download
    from tqdm.auto import tqdm

    base_dir = Path(data_dir)
    images_dir = base_dir / "train2014"
    images_dir.mkdir(parents=True, exist_ok=True)

    if required_filenames is None:
        target_set = collect_required_image_filenames(cache_dir=cache_dir)
    else:
        target_set = {os.path.basename(fn) for fn in required_filenames}

    if max_images is not None:
        target_set = set(sorted(target_set)[: int(max_images)])

    missing = {fn for fn in target_set if not (images_dir / fn).is_file()}
    if not missing:
        logger.info("All %d required COCO images already present in %s", len(target_set), images_dir)
        return images_dir

    enable_hf_transfer()
    tmp_dir = base_dir / "_tmp_dl_images"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        logger.info(
            "Downloading train2014.zip from %s to selectively extract %d images...",
            repo_id,
            len(missing),
        )
        zip_path = hf_hub_download(
            repo_id=repo_id,
            filename="train2014.zip",
            repo_type="dataset",
            local_dir=str(tmp_dir),
            cache_dir=str(tmp_dir / "hf_cache"),
        )
        with zipfile.ZipFile(zip_path, "r") as zf:
            members = [
                info
                for info in zf.infolist()
                if not info.is_dir() and os.path.basename(info.filename) in missing
            ]
            for info in tqdm(members, desc="Extracting COCO train2014", unit="img"):
                out_file = images_dir / os.path.basename(info.filename)
                with zf.open(info, "r") as src, open(out_file, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    extracted_count = sum(1 for fn in target_set if (images_dir / fn).is_file())
    logger.info("Prepared %d/%d COCO images in %s", extracted_count, len(target_set), images_dir)
    return images_dir


def prepare_all_datasets(
    data_dir: Optional[Union[str, Path]] = None,
    include_captions: bool = True,
    include_images: bool = True,
    max_images: Optional[int] = None,
    datasets_list: Sequence[str] = ("refcoco", "refcoco+", "refcocog"),
    cache_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Download HuggingFace annotations, build eval leakage filter, and prepare COCO files."""
    root = Path(data_dir) if data_dir is not None else Path(get_default_data_dir())
    root.mkdir(parents=True, exist_ok=True)

    eval_ids = collect_eval_image_ids(
        data_dir=root,
        datasets_list=datasets_list,
        cache_dir=cache_dir,
    )

    captions_path: Optional[Path] = None
    if include_captions:
        captions_path = prepare_coco_captions(root)

    images_dir: Optional[Path] = None
    if include_images:
        req_files = collect_required_image_filenames(datasets_list=datasets_list, cache_dir=cache_dir)
        images_dir = prepare_coco_images(
            root,
            required_filenames=req_files,
            max_images=max_images,
            cache_dir=cache_dir,
        )

    return {
        "data_dir": str(root),
        "images_dir": str(images_dir) if images_dir is not None else None,
        "captions_json": str(captions_path) if captions_path is not None else None,
        "num_eval_image_ids": len(eval_ids),
        "datasets": [normalize_dataset_name(d) for d in datasets_list],
    }


__all__ = [
    "HF_REFCOCO_REPOS",
    "HF_COCO_REPO",
    "HF_SPLIT_MAP",
    "DATASET_ALIASES",
    "normalize_dataset_name",
    "normalize_split_name",
    "coco_train2014_filename",
    "enable_hf_transfer",
    "load_refcoco_hf_split",
    "collect_eval_image_ids",
    "collect_required_image_filenames",
    "prepare_coco_captions",
    "prepare_coco_images",
    "prepare_all_datasets",
]
