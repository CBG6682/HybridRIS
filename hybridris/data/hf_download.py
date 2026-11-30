"""Automated HuggingFace dataset downloaders with ZSTD Parquet caching and fallback."""

import json
import os
import shutil
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Union

from hybridris.utils.logging import (
    get_default_data_dir,
    get_logger,
    get_tqdm,
    redact_secrets,
    silence_hf_progress_bars,
)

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
HF_FILTERED_CACHE_REPO = "CBG6682/HybridRIS"
HF_FILTERED_PREFIX = "datasets/filtered"
HF_IMAGES_PREFIX = "datasets/filtered/images"
DEFAULT_IMAGE_SHARD_SIZE = 3000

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


def _get_hf_token() -> Optional[str]:
    from hybridris.engine.hf_checkpoint import resolve_hf_token

    return resolve_hf_token()


# =========================================================================
# 2. RefCOCO / RefCOCO+ / RefCOCOg Raw Loading & Leakage Filter
# =========================================================================
def load_refcoco_hf_split(
    dataset_name: str,
    split: str,
    cache_dir: Optional[str] = None,
):
    """Load a RefCOCO family split from HuggingFace Parquet repositories."""
    from datasets import load_dataset

    silence_hf_progress_bars()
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
    hf_repo_id: Optional[str] = None,
    push_to_hf: bool = False,
) -> Set[int]:
    """
    Collect all COCO image_ids appearing in any val/test split across all datasets.

    Checks local/HF filtered Parquet cache first before scanning raw HuggingFace datasets.
    """
    del push_to_hf  # Upload happens in build_filtered_metadata_cache when building full cache.
    if data_dir is not None and not force_refresh:
        fc_dir = Path(data_dir) / "filtered_cache"
        parquet_eval = fc_dir / "eval_image_ids.parquet"
        if parquet_eval.is_file():
            return load_filtered_eval_ids_parquet(fc_dir)
        if hf_repo_id and _try_download_filtered_metadata_from_hf(fc_dir, hf_repo_id, _get_hf_token()):
            if parquet_eval.is_file():
                return load_filtered_eval_ids_parquet(fc_dir)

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
    filtered_cache_dir: Optional[Union[str, Path]] = None,
) -> Set[str]:
    """Collect unique COCO train2014 filenames from filtered cache or raw HF datasets."""
    if filtered_cache_dir is not None:
        ris_pq = Path(filtered_cache_dir) / "ris_records.parquet"
        if ris_pq.is_file():
            import pyarrow.parquet as pq

            table = pq.read_table(str(ris_pq), columns=["file_name"])
            return {str(fn) for fn in table["file_name"].to_pylist() if fn}

    filenames: Set[str] = set()
    for ds_name in datasets_list:
        ds_key = normalize_dataset_name(ds_name)
        for split_key in HF_SPLIT_MAP[ds_key]:
            hf_ds = load_refcoco_hf_split(ds_key, split_key, cache_dir=cache_dir)
            for img_id in hf_ds["image_id"]:
                filenames.add(coco_train2014_filename(int(img_id)))
    return filenames


# =========================================================================
# 3. Filtered Parquet Dataset Cache (Read / Write / HF Sync + Fallback)
# =========================================================================
def _write_zstd_parquet(data: Dict[str, List[Any]], path: Path, schema: Any = None) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".parquet.tmp")
    table = pa.table(data, schema=schema)
    pq.write_table(table, str(tmp_path), compression="zstd")
    os.replace(tmp_path, path)
    return path


def load_filtered_eval_ids_parquet(filtered_cache_dir: Union[str, Path]) -> Set[int]:
    """Load filtered eval_image_ids from Parquet."""
    import pyarrow.parquet as pq

    path = Path(filtered_cache_dir) / "eval_image_ids.parquet"
    table = pq.read_table(str(path), columns=["image_id"])
    return {int(v) for v in table["image_id"].to_pylist()}


def load_filtered_distill_texts_parquet(
    filtered_cache_dir: Union[str, Path],
    split: str = "train",
) -> List[str]:
    """Load deduplicated Stage 1 distillation texts from Parquet."""
    import pyarrow.parquet as pq

    fname = "distill_train_texts.parquet" if split == "train" else "distill_val_texts.parquet"
    path = Path(filtered_cache_dir) / fname
    table = pq.read_table(str(path), columns=["text"])
    return [str(v) for v in table["text"].to_pylist()]


def load_filtered_ris_records_parquet(
    filtered_cache_dir: Union[str, Path],
    datasets_list: Sequence[str],
    split: str,
    exclude_image_ids: Optional[Set[int]] = None,
) -> List[Dict[str, Any]]:
    """Load flattened RefCOCO/+/g records for matching datasets and split from Parquet."""
    import pyarrow.parquet as pq

    if not datasets_list:
        return []

    canon_datasets = [normalize_dataset_name(d) for d in datasets_list]
    dnf_filters = [
        [("dataset", "=", ds_key), ("split", "=", normalize_split_name(ds_key, split))]
        for ds_key in canon_datasets
    ]
    path = Path(filtered_cache_dir) / "ris_records.parquet"

    table = pq.read_table(str(path), filters=dnf_filters)
    cols = table.to_pydict()
    image_ids = cols.get("image_id", [])
    n_rows = len(image_ids)
    keys = list(cols.keys())
    if exclude_image_ids:
        excl = {int(x) for x in exclude_image_ids}
        return [
            {k: cols[k][i] for k in keys}
            for i in range(n_rows)
            if int(image_ids[i]) not in excl
        ]
    return [{k: cols[k][i] for k in keys} for i in range(n_rows)]


def _try_download_filtered_metadata_from_hf(
    fc_dir: Path,
    repo_id: str,
    token: Optional[str],
) -> bool:
    """Try downloading pre-filtered Parquet dataset cache from HuggingFace Hub."""
    silence_hf_progress_bars()
    try:
        from huggingface_hub import hf_hub_download

        enable_hf_transfer()
        manifest_cached = hf_hub_download(
            repo_id=repo_id,
            filename=f"{HF_FILTERED_PREFIX}/manifest.json",
            repo_type="model",
            token=token,
        )
        with open(manifest_cached, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        files = manifest.get("files", [])
        if not files:
            return False

        fc_dir.mkdir(parents=True, exist_ok=True)
        for fname in files:
            cached = hf_hub_download(
                repo_id=repo_id,
                filename=f"{HF_FILTERED_PREFIX}/{fname}",
                repo_type="model",
                token=token,
            )
            shutil.copy2(cached, fc_dir / fname)

        shutil.copy2(manifest_cached, fc_dir / "manifest.json")
        logger.info("Downloaded filtered Parquet cache from hf://%s/%s", repo_id, HF_FILTERED_PREFIX)
        return True
    except Exception as exc:
        logger.info(
            "Filtered Parquet cache unavailable on hf://%s (%s); will build from raw datasets.",
            repo_id,
            redact_secrets(str(exc)),
        )
        return False


def _upload_filtered_metadata_to_hf(
    fc_dir: Path,
    files: Sequence[str],
    repo_id: str,
    token: Optional[str],
) -> bool:
    """Upload compressed Parquet files and manifest.json to HuggingFace Hub."""
    silence_hf_progress_bars()
    if not token:
        logger.info("HF_TOKEN unavailable; skipping upload of filtered Parquet dataset.")
        return False
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
        for fname in list(files) + ["manifest.json"]:
            fpath = fc_dir / fname
            if not fpath.is_file():
                continue
            remote = f"{HF_FILTERED_PREFIX}/{fname}"
            api.upload_file(
                path_or_fileobj=str(fpath),
                path_in_repo=remote,
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"Cache filtered dataset {fname}",
            )
        logger.info("Uploaded filtered Parquet dataset cache to hf://%s/%s", repo_id, HF_FILTERED_PREFIX)
        return True
    except Exception as exc:
        logger.warning(
            "Failed to upload filtered Parquet dataset cache (%s)",
            redact_secrets(str(exc)),
        )
        return False


def _hf_file_exists(repo_id: str, path_in_repo: str, token: Optional[str]) -> bool:
    """Return True if path_in_repo exists in HuggingFace model repository."""
    try:
        from huggingface_hub import HfApi

        return bool(HfApi(token=token).file_exists(repo_id=repo_id, filename=path_in_repo, repo_type="model"))
    except Exception:
        return False


def build_filtered_metadata_cache(
    data_dir: Union[str, Path],
    datasets_list: Sequence[str] = ("refcoco", "refcoco+", "refcocog"),
    include_captions: bool = True,
    hf_repo_id: Optional[str] = HF_FILTERED_CACHE_REPO,
    push_to_hf: bool = True,
    cache_dir: Optional[str] = None,
) -> Path:
    """
    Ensure leakage-filtered Parquet metadata cache exists locally.

    Checks local cache -> HuggingFace cached Parquet -> fallback build from raw datasets + upload.
    """
    import pyarrow as pa
    from hybridris.data.coco_captions import load_coco_caption_texts
    from hybridris.data.refcoco import extract_refcoco_records

    root = Path(data_dir)
    fc_dir = root / "filtered_cache"
    required_files = [
        "eval_image_ids.parquet",
        "distill_train_texts.parquet",
        "distill_val_texts.parquet",
        "ris_records.parquet",
    ]
    token = _get_hf_token()
    if (fc_dir / "manifest.json").is_file() and all((fc_dir / f).is_file() for f in required_files):
        if push_to_hf and hf_repo_id and include_captions and token:
            if not _hf_file_exists(hf_repo_id, f"{HF_FILTERED_PREFIX}/manifest.json", token):
                _upload_filtered_metadata_to_hf(fc_dir, required_files, hf_repo_id, token)
        return fc_dir

    if hf_repo_id and _try_download_filtered_metadata_from_hf(fc_dir, hf_repo_id, token):
        eval_ids = load_filtered_eval_ids_parquet(fc_dir)
        with open(root / "eval_image_ids.json", "w", encoding="utf-8") as f:
            json.dump(sorted(eval_ids), f)
        return fc_dir

    # Fallback: download and filter directly from original HF datasets.
    logger.info("Building filtered Parquet dataset cache from raw HuggingFace sources...")
    eval_ids = collect_eval_image_ids(
        data_dir=root,
        datasets_list=datasets_list,
        cache_dir=cache_dir,
        force_refresh=True,
    )

    all_records: List[Dict[str, Any]] = []
    val_texts_raw: List[str] = []
    train_texts_raw: List[str] = []

    for ds_name in datasets_list:
        ds_key = normalize_dataset_name(ds_name)
        for split_key in HF_SPLIT_MAP[ds_key]:
            hf_ds = load_refcoco_hf_split(ds_key, split_key, cache_dir=cache_dir)
            excl = eval_ids if split_key == "train" else None
            recs = extract_refcoco_records(hf_ds, ds_key, split_key, exclude_image_ids=excl)
            all_records.extend(recs)
            if split_key == "train":
                train_texts_raw.extend(r["text"] for r in recs)
            elif ds_key == "refcoco" and split_key == "val":
                val_texts_raw.extend(r["text"] for r in recs)

    if include_captions:
        captions_path = prepare_coco_captions(root)
        train_texts_raw.extend(load_coco_caption_texts(captions_path, exclude_image_ids=eval_ids))

    def _dedup(items: Sequence[str]) -> List[str]:
        seen: Set[str] = set()
        out: List[str] = []
        for s in items:
            c = str(s).strip()
            if c and c not in seen:
                seen.add(c)
                out.append(c)
        return out

    distill_train = _dedup(train_texts_raw)
    distill_val = _dedup(val_texts_raw)

    _write_zstd_parquet(
        {"image_id": sorted(eval_ids)},
        fc_dir / "eval_image_ids.parquet",
        schema=pa.schema([("image_id", pa.int64())]),
    )
    _write_zstd_parquet(
        {"text": distill_train},
        fc_dir / "distill_train_texts.parquet",
        schema=pa.schema([("text", pa.string())]),
    )
    _write_zstd_parquet(
        {"text": distill_val},
        fc_dir / "distill_val_texts.parquet",
        schema=pa.schema([("text", pa.string())]),
    )

    rec_cols: Dict[str, List[Any]] = {
        "dataset": [],
        "split": [],
        "image_id": [],
        "file_name": [],
        "orig_h": [],
        "orig_w": [],
        "ann_id": [],
        "ref_id": [],
        "sent_id": [],
        "text": [],
        "raw_anns": [],
    }
    for r in all_records:
        rec_cols["dataset"].append(str(r["dataset"]))
        rec_cols["split"].append(str(r["split"]))
        rec_cols["image_id"].append(int(r["image_id"]))
        rec_cols["file_name"].append(str(r["file_name"]))
        rec_cols["orig_h"].append(int(r["orig_h"]))
        rec_cols["orig_w"].append(int(r["orig_w"]))
        rec_cols["ann_id"].append(int(r["ann_id"]))
        rec_cols["ref_id"].append(int(r["ref_id"]))
        rec_cols["sent_id"].append(int(r["sent_id"]))
        rec_cols["text"].append(str(r["text"]))
        ra = r.get("raw_anns", {})
        rec_cols["raw_anns"].append(ra if isinstance(ra, str) else json.dumps(ra))

    ris_schema = pa.schema(
        [
            ("dataset", pa.string()),
            ("split", pa.string()),
            ("image_id", pa.int64()),
            ("file_name", pa.string()),
            ("orig_h", pa.int32()),
            ("orig_w", pa.int32()),
            ("ann_id", pa.int64()),
            ("ref_id", pa.int64()),
            ("sent_id", pa.int64()),
            ("text", pa.string()),
            ("raw_anns", pa.string()),
        ]
    )
    _write_zstd_parquet(rec_cols, fc_dir / "ris_records.parquet", schema=ris_schema)

    manifest = {
        "datasets": [normalize_dataset_name(d) for d in datasets_list],
        "num_eval_image_ids": len(eval_ids),
        "num_distill_train": len(distill_train),
        "num_distill_val": len(distill_val),
        "num_ris_records": len(all_records),
        "files": required_files,
    }
    with open(fc_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    if push_to_hf and hf_repo_id and include_captions:
        _upload_filtered_metadata_to_hf(fc_dir, required_files, hf_repo_id, token)

    return fc_dir


# =========================================================================
# 4. Selective Extraction & Parquet Sharding of COCO 2014 Images
# =========================================================================
def prepare_coco_captions(
    data_dir: Union[str, Path],
    repo_id: str = HF_COCO_REPO,
) -> Path:
    """Download annotations_trainval2014.zip from HF and extract captions_train2014.json."""
    from huggingface_hub import hf_hub_download

    silence_hf_progress_bars()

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
            token=_get_hf_token(),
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


def _try_download_images_from_hf_parquet(
    images_dir: Path,
    target_set: Set[str],
    repo_id: str,
    token: Optional[str],
) -> bool:
    """Try restoring filtered COCO images from Parquet shards cached on HuggingFace Hub."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    silence_hf_progress_bars()
    tqdm = get_tqdm()

    tmp_dir = images_dir.parent / "_tmp_dl_img_shards"
    shard_cache = tmp_dir / "hf_cache"
    try:
        enable_hf_transfer()
        shard_cache.mkdir(parents=True, exist_ok=True)
        manifest_path = hf_hub_download(
            repo_id=repo_id,
            filename=f"{HF_FILTERED_PREFIX}/images_manifest.json",
            repo_type="model",
            token=token,
            cache_dir=str(shard_cache),
        )
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        shards = manifest.get("shards", [])
        if not shards:
            return False

        for shard_name in tqdm(shards, desc="Downloading HF image Parquet shards", unit="shard"):
            shard_cache.mkdir(parents=True, exist_ok=True)
            cached = hf_hub_download(
                repo_id=repo_id,
                filename=f"{HF_IMAGES_PREFIX}/{shard_name}",
                repo_type="model",
                token=token,
                cache_dir=str(shard_cache),
            )
            table = pq.read_table(cached, columns=["file_name", "image_bytes"])
            fnames = table["file_name"].to_pylist()
            blobs = table["image_bytes"].to_pylist()
            for fn, raw_bytes in zip(fnames, blobs):
                if fn in target_set:
                    out_file = images_dir / fn
                    if not out_file.is_file():
                        with open(out_file, "wb") as dst:
                            dst.write(raw_bytes)
            shutil.rmtree(shard_cache, ignore_errors=True)

        missing = {fn for fn in target_set if not (images_dir / fn).is_file()}
        if not missing:
            logger.info("Restored all %d images from HF Parquet shards.", len(target_set))
            return True
        logger.info("%d images still missing after HF shard restore; falling back to COCO zip.", len(missing))
        return False
    except Exception as exc:
        logger.info(
            "Filtered image Parquet shards unavailable on hf://%s (%s); using COCO source zip.",
            repo_id,
            redact_secrets(str(exc)),
        )
        return False
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _upload_images_as_parquet_shards(
    images_dir: Path,
    target_set: Set[str],
    repo_id: str,
    token: Optional[str],
    shard_size: int = DEFAULT_IMAGE_SHARD_SIZE,
) -> bool:
    """Stream filtered COCO JPEGs into ZSTD Parquet shards and upload to HuggingFace Hub."""
    silence_hf_progress_bars()
    if not token:
        logger.info("HF_TOKEN unavailable; skipping upload of filtered image Parquet shards.")
        return False

    import pyarrow as pa
    from huggingface_hub import HfApi

    tqdm = get_tqdm()

    sorted_files = sorted(fn for fn in target_set if (images_dir / fn).is_file())
    if not sorted_files:
        return False

    tmp_dir = images_dir.parent / "_tmp_ul_img_shards"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    schema = pa.schema([("file_name", pa.string()), ("image_bytes", pa.binary())])

    try:
        api = HfApi(token=token)
        api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
        existing = set(api.list_repo_files(repo_id=repo_id, repo_type="model"))

        shard_names: List[str] = []
        total_shards = (len(sorted_files) + shard_size - 1) // shard_size
        for s_idx in tqdm(range(total_shards), desc="Uploading image Parquet shards", unit="shard"):
            chunk = sorted_files[s_idx * shard_size : (s_idx + 1) * shard_size]
            shard_name = f"coco_train2014-{s_idx:05d}-of-{total_shards:05d}.parquet"
            shard_names.append(shard_name)
            remote = f"{HF_IMAGES_PREFIX}/{shard_name}"
            if remote in existing:
                continue

            fnames: List[str] = []
            blobs: List[bytes] = []
            for fn in chunk:
                with open(images_dir / fn, "rb") as src:
                    fnames.append(fn)
                    blobs.append(src.read())

            local_shard = tmp_dir / shard_name
            _write_zstd_parquet({"file_name": fnames, "image_bytes": blobs}, local_shard, schema=schema)
            api.upload_file(
                path_or_fileobj=str(local_shard),
                path_in_repo=remote,
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"Upload filtered image shard {shard_name}",
            )
            os.remove(local_shard)

        manifest_local = tmp_dir / "images_manifest.json"
        with open(manifest_local, "w", encoding="utf-8") as f:
            json.dump(
                {"total_images": len(sorted_files), "num_shards": len(shard_names), "shards": shard_names},
                f,
                indent=2,
            )
        api.upload_file(
            path_or_fileobj=str(manifest_local),
            path_in_repo=f"{HF_FILTERED_PREFIX}/images_manifest.json",
            repo_id=repo_id,
            repo_type="model",
            commit_message="Upload filtered COCO image shards manifest",
        )
        logger.info("Cached %d filtered COCO images in %d HF Parquet shards.", len(sorted_files), len(shard_names))
        return True
    except Exception as exc:
        logger.warning("Failed to upload image Parquet shards (%s)", redact_secrets(str(exc)))
        return False
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def prepare_coco_images(
    data_dir: Union[str, Path],
    required_filenames: Optional[Iterable[str]] = None,
    max_images: Optional[int] = None,
    repo_id: str = HF_COCO_REPO,
    hf_cache_repo_id: Optional[str] = HF_FILTERED_CACHE_REPO,
    push_to_hf: bool = True,
    cache_dir: Optional[str] = None,
) -> Path:
    """
    Prepare required RefCOCO images via HF Parquet shards first, falling back to COCO train2014.zip.

    Removes temporary archives immediately after extraction to preserve disk space.
    """
    from huggingface_hub import hf_hub_download

    silence_hf_progress_bars()
    tqdm = get_tqdm()

    base_dir = Path(data_dir)
    images_dir = base_dir / "train2014"
    images_dir.mkdir(parents=True, exist_ok=True)

    if required_filenames is None:
        fc_dir = base_dir / "filtered_cache"
        target_set = collect_required_image_filenames(
            cache_dir=cache_dir,
            filtered_cache_dir=fc_dir if fc_dir.is_dir() else None,
        )
    else:
        target_set = {os.path.basename(fn) for fn in required_filenames}

    if max_images is not None:
        target_set = set(sorted(target_set)[: int(max_images)])

    missing = {fn for fn in target_set if not (images_dir / fn).is_file()}
    token = _get_hf_token()
    if not missing:
        logger.info("All %d required COCO images already present in %s", len(target_set), images_dir)
        if push_to_hf and hf_cache_repo_id and max_images is None and token:
            if not _hf_file_exists(hf_cache_repo_id, f"{HF_FILTERED_PREFIX}/images_manifest.json", token):
                _upload_images_as_parquet_shards(images_dir, target_set, hf_cache_repo_id, token)
        return images_dir

    if hf_cache_repo_id and max_images is None:
        if _try_download_images_from_hf_parquet(images_dir, missing, hf_cache_repo_id, token):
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
            token=token,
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

    if push_to_hf and hf_cache_repo_id and max_images is None and extracted_count == len(target_set):
        _upload_images_as_parquet_shards(images_dir, target_set, hf_cache_repo_id, token)

    return images_dir


def prepare_all_datasets(
    data_dir: Optional[Union[str, Path]] = None,
    include_captions: bool = True,
    include_images: bool = True,
    max_images: Optional[int] = None,
    datasets_list: Sequence[str] = ("refcoco", "refcoco+", "refcocog"),
    hf_repo_id: Optional[str] = HF_FILTERED_CACHE_REPO,
    push_to_hf: bool = True,
    cache_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Prepare leakage-filtered Parquet metadata & COCO images (HF cached with raw-source fallback).
    """
    root = Path(data_dir) if data_dir is not None else Path(get_default_data_dir())
    root.mkdir(parents=True, exist_ok=True)

    is_full_set = {normalize_dataset_name(d) for d in datasets_list} == {
        "refcoco",
        "refcoco+",
        "refcocog",
    }
    logger.info("Synchronizing filtered metadata cache for %s...", list(datasets_list))
    fc_dir = build_filtered_metadata_cache(
        data_dir=root,
        datasets_list=datasets_list,
        include_captions=include_captions,
        hf_repo_id=hf_repo_id if is_full_set else None,
        push_to_hf=bool(push_to_hf and is_full_set),
        cache_dir=cache_dir,
    )
    eval_ids = load_filtered_eval_ids_parquet(fc_dir)
    logger.info("Metadata cache ready at %s (%d eval image_ids).", fc_dir, len(eval_ids))

    captions_path: Optional[Path] = root / "annotations" / "captions_train2014.json"
    if not captions_path.is_file():
        captions_path = None

    images_dir: Optional[Path] = None
    if include_images:
        req_files = collect_required_image_filenames(
            datasets_list=datasets_list,
            cache_dir=cache_dir,
            filtered_cache_dir=fc_dir,
        )
        logger.info("Synchronizing %d required COCO images into %s...", len(req_files), root / "train2014")
        images_dir = prepare_coco_images(
            root,
            required_filenames=req_files,
            max_images=max_images,
            hf_cache_repo_id=hf_repo_id if is_full_set else None,
            push_to_hf=bool(push_to_hf and is_full_set),
            cache_dir=cache_dir,
        )

    return {
        "data_dir": str(root),
        "filtered_cache_dir": str(fc_dir),
        "images_dir": str(images_dir) if images_dir is not None else None,
        "captions_json": str(captions_path) if captions_path is not None else None,
        "num_eval_image_ids": len(eval_ids),
        "datasets": [normalize_dataset_name(d) for d in datasets_list],
    }


__all__ = [
    "HF_REFCOCO_REPOS",
    "HF_COCO_REPO",
    "HF_FILTERED_CACHE_REPO",
    "HF_SPLIT_MAP",
    "DATASET_ALIASES",
    "normalize_dataset_name",
    "normalize_split_name",
    "coco_train2014_filename",
    "enable_hf_transfer",
    "load_refcoco_hf_split",
    "collect_eval_image_ids",
    "collect_required_image_filenames",
    "load_filtered_eval_ids_parquet",
    "load_filtered_distill_texts_parquet",
    "load_filtered_ris_records_parquet",
    "build_filtered_metadata_cache",
    "prepare_coco_captions",
    "prepare_coco_images",
    "prepare_all_datasets",
]
