"""Dataset loaders, HuggingFace downloaders, and Dual cu_seqlens collators."""

from hybridris.data.hf_download import (
    DATASET_ALIASES,
    HF_COCO_REPO,
    HF_FILTERED_CACHE_REPO,
    HF_REFCOCO_REPOS,
    HF_SPLIT_MAP,
    build_filtered_metadata_cache,
    coco_train2014_filename,
    collect_eval_image_ids,
    collect_required_image_filenames,
    enable_hf_transfer,
    load_filtered_distill_texts_parquet,
    load_filtered_eval_ids_parquet,
    load_filtered_ris_records_parquet,
    load_refcoco_hf_split,
    normalize_dataset_name,
    normalize_split_name,
    prepare_all_datasets,
    prepare_coco_captions,
    prepare_coco_images,
)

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

try:
    from hybridris.data.coco_captions import DistillTextDataset, load_coco_caption_texts
    from hybridris.data.collate import VarlenRISCollator, VarlenTextCollator, build_dataloader_kwargs
    from hybridris.data.refcoco import (
        CLIP_MEAN,
        CLIP_STD,
        CLIPVarlenTokenizer,
        RefCOCODataset,
        compute_letterbox_params,
        decode_coco_segmentation,
        extract_refcoco_records,
        image_to_clip_tensor,
        letterbox_image,
        letterbox_mask,
        unletterbox_logits,
    )

    __all__ += [
        "CLIP_MEAN",
        "CLIP_STD",
        "compute_letterbox_params",
        "letterbox_image",
        "image_to_clip_tensor",
        "letterbox_mask",
        "unletterbox_logits",
        "decode_coco_segmentation",
        "CLIPVarlenTokenizer",
        "extract_refcoco_records",
        "RefCOCODataset",
        "load_coco_caption_texts",
        "DistillTextDataset",
        "VarlenTextCollator",
        "VarlenRISCollator",
        "build_dataloader_kwargs",
    ]
except ImportError:
    pass
