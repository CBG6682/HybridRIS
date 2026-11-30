"""HuggingFace Hub checkpoint, auto-resume, and wheel cache manager."""

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from hybridris.utils.logging import get_logger, redact_secrets

logger = get_logger(__name__)


def resolve_hf_token(explicit_token: Optional[str] = None) -> Optional[str]:
    """
    Resolve HF_TOKEN dynamically without hardcoding secrets.

    Priority: explicit argument -> environment variables -> Kaggle Secrets -> Colab Secrets.
    """
    if explicit_token and explicit_token.strip():
        return explicit_token.strip()

    env_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if env_tok and env_tok.strip():
        return env_tok.strip()

    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        secret = UserSecretsClient().get_secret("HF_TOKEN")
        if secret and str(secret).strip():
            return str(secret).strip()
    except Exception:
        pass

    try:
        from google.colab import userdata  # type: ignore

        secret = userdata.get("HF_TOKEN")
        if secret and str(secret).strip():
            return str(secret).strip()
    except Exception:
        pass

    return None


def get_runtime_env_tag() -> str:
    """Build deterministic environment tag 'py{ver}_torch{ver}_cu{ver}_{sm}' for wheels."""
    py_tag = f"py{sys.version_info.major}{sys.version_info.minor}"
    try:
        import torch

        torch_ver = ".".join(torch.__version__.split("+")[0].split(".")[:2])
        if torch.version.cuda:
            cu_tag = "cu" + torch.version.cuda.replace(".", "")
        else:
            cu_tag = "cpu"
        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(0)
            sm_tag = f"sm{major}{minor}"
        else:
            sm_tag = "cpu"
        return f"{py_tag}_torch{torch_ver}_{cu_tag}_{sm_tag}"
    except ImportError:
        return f"{py_tag}_notorch_cpu"


class HFCheckpointManager:
    """Manage local and HuggingFace Hub checkpoints (best/last) and prebuilt wheels."""

    def __init__(
        self,
        repo_id: str = "CBG6682/HybridRIS",
        local_dir: Union[str, Path] = "./checkpoints",
        token: Optional[str] = None,
        enabled: bool = True,
    ) -> None:
        self.repo_id = str(repo_id)
        self.local_dir = Path(local_dir)
        self.local_dir.mkdir(parents=True, exist_ok=True)
        self.token = resolve_hf_token(token)
        self.enabled = bool(enabled)
        self.last_upload_ok: bool = False

    def local_path(self, stage_prefix: str, filename: str) -> Path:
        clean_stage = stage_prefix.strip("/")
        return self.local_dir / clean_stage / filename

    def remote_path(self, stage_prefix: str, filename: str) -> str:
        clean_stage = stage_prefix.strip("/")
        return f"checkpoints/{clean_stage}/{filename}"

    def ensure_repo(self) -> bool:
        """Ensure target HuggingFace model repository exists."""
        if not self.enabled:
            return False
        if not self.token:
            logger.warning("HF_TOKEN unavailable; skipping HuggingFace repo creation/upload.")
            return False
        try:
            from huggingface_hub import HfApi

            HfApi(token=self.token).create_repo(
                repo_id=self.repo_id,
                repo_type="model",
                exist_ok=True,
            )
            return True
        except Exception as exc:
            logger.warning("Failed to ensure HuggingFace repo %s: %s", self.repo_id, redact_secrets(str(exc)))
            return False

    def save_checkpoint(
        self,
        stage_prefix: str,
        filename: str,
        state: Dict[str, Any],
        upload: bool = True,
    ) -> Path:
        """Atomically save checkpoint locally and optionally upload to HuggingFace Hub."""
        import torch

        target_path = self.local_path(stage_prefix, filename)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")

        torch.save(state, str(tmp_path))
        os.replace(tmp_path, target_path)

        self.last_upload_ok = False
        if upload and self.enabled and self.token:
            try:
                from huggingface_hub import HfApi

                self.ensure_repo()
                remote = self.remote_path(stage_prefix, filename)
                HfApi(token=self.token).upload_file(
                    path_or_fileobj=str(target_path),
                    path_in_repo=remote,
                    repo_id=self.repo_id,
                    repo_type="model",
                    commit_message=f"Update {remote}",
                )
                self.last_upload_ok = True
                logger.info("Uploaded checkpoint to hf://%s/%s", self.repo_id, remote)
            except Exception as exc:
                self.last_upload_ok = False
                logger.warning("HuggingFace checkpoint upload failed (%s): %s", filename, redact_secrets(str(exc)))

        return target_path

    def download_checkpoint(
        self,
        stage_prefix: str,
        filename: str,
        force_download: bool = False,
    ) -> Optional[Path]:
        """Return local checkpoint path, pulling from HuggingFace Hub when missing."""
        target_path = self.local_path(stage_prefix, filename)
        if target_path.is_file() and not force_download:
            return target_path

        if not self.enabled:
            return target_path if target_path.is_file() else None

        try:
            from huggingface_hub import hf_hub_download

            remote = self.remote_path(stage_prefix, filename)
            cached = hf_hub_download(
                repo_id=self.repo_id,
                filename=remote,
                repo_type="model",
                token=self.token,
                force_download=force_download,
            )
            target_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cached, target_path)
            logger.info("Downloaded checkpoint hf://%s/%s -> %s", self.repo_id, remote, target_path)
            return target_path
        except Exception as exc:
            logger.info("Remote checkpoint %s/%s not available (%s)", stage_prefix, filename, redact_secrets(str(exc)))
            return None

    def load_last_for_resume(
        self,
        stage_prefix: str,
        resume_from_last: bool = True,
        force_download: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """
        Load last.pt for automatic training resumption.

        Returns None cleanly if resume_from_last is False, missing, or corrupted.
        """
        if not resume_from_last:
            return None

        ckpt_path = self.download_checkpoint(
            stage_prefix=stage_prefix,
            filename="last.pt",
            force_download=force_download,
        )
        if ckpt_path is None or not ckpt_path.is_file():
            logger.info("No last.pt found for %s; starting from epoch 0.", stage_prefix)
            return None

        try:
            import torch

            payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
            logger.info(
                "Resuming %s from %s (completed epoch=%s)",
                stage_prefix,
                ckpt_path,
                payload.get("epoch", "?"),
            )
            return payload
        except Exception as exc:
            logger.warning("Failed to load %s (%s); starting fresh.", ckpt_path, redact_secrets(str(exc)))
            return None

    def download_wheels_for_env(
        self,
        target_dir: Union[str, Path],
        env_tag: Optional[str] = None,
    ) -> List[Path]:
        """Download environment-matched CUDA wheels from HuggingFace Hub if present."""
        if not self.enabled:
            return []
        tag = env_tag or get_runtime_env_tag()
        prefix = f"wheels/{tag}/"
        dest_root = Path(target_dir)
        dest_root.mkdir(parents=True, exist_ok=True)

        try:
            from huggingface_hub import HfApi, hf_hub_download

            api = HfApi(token=self.token)
            files = api.list_repo_files(repo_id=self.repo_id, repo_type="model")
            wheel_files = [f for f in files if f.startswith(prefix) and f.endswith(".whl")]
            downloaded: List[Path] = []
            for remote in wheel_files:
                cached = hf_hub_download(
                    repo_id=self.repo_id,
                    filename=remote,
                    repo_type="model",
                    token=self.token,
                )
                out_path = dest_root / os.path.basename(remote)
                shutil.copy2(cached, out_path)
                downloaded.append(out_path)
            if downloaded:
                logger.info("Fetched %d cached wheel(s) for %s", len(downloaded), tag)
            return downloaded
        except Exception as exc:
            logger.info("Could not fetch wheels for %s (%s)", tag, redact_secrets(str(exc)))
            return []

    def upload_wheels_for_env(
        self,
        wheel_paths: Sequence[Union[str, Path]],
        env_tag: Optional[str] = None,
    ) -> List[str]:
        """Upload compiled CUDA wheels tagged by Python/PyTorch/CUDA/SM environment."""
        if not self.enabled or not self.token:
            logger.warning("HuggingFace wheel upload skipped (enabled=%s, token=%s)", self.enabled, bool(self.token))
            return []

        tag = env_tag or get_runtime_env_tag()
        uploaded: List[str] = []
        try:
            from huggingface_hub import HfApi

            self.ensure_repo()
            api = HfApi(token=self.token)
            for whl in wheel_paths:
                whl_path = Path(whl)
                if not whl_path.is_file():
                    continue
                remote = f"wheels/{tag}/{whl_path.name}"
                api.upload_file(
                    path_or_fileobj=str(whl_path),
                    path_in_repo=remote,
                    repo_id=self.repo_id,
                    repo_type="model",
                    commit_message=f"Upload wheel {remote}",
                )
                uploaded.append(remote)
                logger.info("Uploaded wheel to hf://%s/%s", self.repo_id, remote)
        except Exception as exc:
            logger.warning("Failed to upload wheels for %s: %s", tag, redact_secrets(str(exc)))
        return uploaded

    def save_json(
        self,
        stage_prefix: str,
        filename: str,
        payload: Any,
        upload: bool = True,
    ) -> Path:
        """Atomically save a JSON artifact locally and optionally upload to HuggingFace Hub."""
        target_path = self.local_path(stage_prefix, filename)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_path, target_path)

        if upload and self.enabled and self.token:
            remote = self.remote_path(stage_prefix, filename)
            self.upload_asset(target_path, remote)
        return target_path

    def download_file(
        self,
        stage_prefix: str,
        filename: str,
        force_download: bool = False,
    ) -> Optional[Path]:
        """Download an arbitrary file under checkpoints/{stage_prefix}/{filename} from HuggingFace."""
        return self.download_checkpoint(
            stage_prefix=stage_prefix,
            filename=filename,
            force_download=force_download,
        )

    def upload_asset(self, local_path: Union[str, Path], remote_path: str) -> bool:
        """Upload a local file (figure PNG, JSON report, etc.) to an arbitrary HF repo path."""
        src = Path(local_path)
        if not src.is_file() or not self.enabled or not self.token:
            return False
        try:
            from huggingface_hub import HfApi

            self.ensure_repo()
            clean_remote = remote_path.lstrip("/")
            HfApi(token=self.token).upload_file(
                path_or_fileobj=str(src),
                path_in_repo=clean_remote,
                repo_id=self.repo_id,
                repo_type="model",
                commit_message=f"Upload asset {clean_remote}",
            )
            logger.info("Uploaded asset to hf://%s/%s", self.repo_id, clean_remote)
            return True
        except Exception as exc:
            logger.warning("Asset upload failed (%s): %s", src.name, redact_secrets(str(exc)))
            return False


__all__ = [
    "resolve_hf_token",
    "get_runtime_env_tag",
    "HFCheckpointManager",
]
