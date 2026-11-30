"""CLI script to install HF-cached CUDA wheels or recompile with shared CUTLASS."""

import argparse
import glob
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hybridris.utils.logging import get_logger

logger = get_logger("hybridris.setup_wheels")


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for CUDA wheel installation and recompilation."""
    parser = argparse.ArgumentParser(description="Install cached HF CUDA wheels or rebuild using shared CUTLASS")
    parser.add_argument("--hf-repo", type=str, default="CBG6682/HybridRIS")
    parser.add_argument("--force-rebuild", action="store_true", help="Force clean CUDA recompilation from source")
    parser.add_argument("--no-upload", action="store_true", help="Do not upload freshly built wheels to HF")
    parser.add_argument("--max-jobs", type=int, default=2)
    return parser


def _run(cmd: List[str], cwd: Path, env: dict = None) -> None:
    logger.info("$ %s", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd), env=env, check=True)


def verify_cuda_extensions() -> bool:
    """Verify deltanet_v2._C and varlen_transformer._C load and execute FP16 ops on GPU."""
    # Run verification in a fresh subprocess so newly installed wheels reload cleanly.
    check_code = (
        "import torch; "
        "assert torch.cuda.is_available(), 'CUDA GPU unavailable'; "
        "from deltanet_v2 import DeltaBlock, _C as dn_c; "
        "from varlen_transformer import VarlenFlashGQA, RotaryPositionalEmbedding, _C as vt_c; "
        "print('[Verify] deltanet_v2._C:', dn_c.__file__); "
        "print('[Verify] varlen_transformer._C:', vt_c.__file__); "
        "dev = torch.device('cuda'); "
        "cu = torch.tensor([0, 12, 31], dtype=torch.int32, device=dev); "
        "db = DeltaBlock(512, 8, 4, d_k=64, d_v=64, chunk_size=64, hidden_dim=1536).to(dev, torch.float16); "
        "x = torch.randn(31, 512, device=dev, dtype=torch.float16, requires_grad=True); "
        "db(x, cu_seqlens=cu, use_kernel=True)[0].sum().backward(); "
        "rope = RotaryPositionalEmbedding(64, max_seq_len=128, device=dev); "
        "sa = VarlenFlashGQA(512, 8, 4, rope=rope).to(dev, torch.float16); "
        "sa(x.detach().requires_grad_(True), cu_seqlens_q=cu, max_seqlen_q=19, is_causal=True).sum().backward(); "
        "ca = VarlenFlashGQA(512, 8, 4, is_cross_attention=True, context_dim=512).to(dev, torch.float16); "
        "ctx = torch.randn(338, 512, device=dev, dtype=torch.float16, requires_grad=True); "
        "cu_k = torch.tensor([0, 169, 338], dtype=torch.int32, device=dev); "
        "ca(x.detach().requires_grad_(True), cu_seqlens_q=cu, context=ctx, cu_seqlens_k=cu_k, max_seqlen_q=19, max_seqlen_k=169).sum().backward(); "
        "torch.cuda.synchronize(); "
        "print('[Verify] CUDA extensions passed Forward+Backward smoke test.')"
    )
    proc = subprocess.run([sys.executable, "-c", check_code], cwd=str(REPO_ROOT))
    return proc.returncode == 0


def install_wheels(wheel_paths: List[Path]) -> None:
    """Install wheel files with --force-reinstall --no-deps --ignore-requires-python."""
    for whl in wheel_paths:
        _run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "--force-reinstall",
                "--no-deps",
                "--ignore-requires-python",
                str(whl),
            ],
            cwd=REPO_ROOT,
        )


def build_and_replace_wheels(max_jobs: int = 2) -> List[Path]:
    """Recompile both CUDA projects using the single shared third_party/cutlass submodule."""
    cutlass_dir = REPO_ROOT / "third_party" / "cutlass"
    if not (cutlass_dir / "include" / "cute" / "tensor.hpp").is_file():
        logger.info("Initializing shared third_party/cutlass submodule...")
        _run(["git", "submodule", "update", "--init", "--depth", "1", "third_party/cutlass"], cwd=REPO_ROOT)

    build_env = os.environ.copy()
    build_env["FORCE_REBUILD"] = "1"
    build_env["MAX_JOBS"] = str(max_jobs)
    build_env["CUTLASS_PATH"] = str(cutlass_dir)

    built_wheels: List[Path] = []
    for proj_name, pkg_name in (
        ("Varlen-Gated-DeltaNet", "deltanet_v2"),
        ("Varlen-Attention", "varlen_transformer"),
    ):
        proj_dir = REPO_ROOT / "third_party" / proj_name
        wheels_dir = proj_dir / "wheels"
        wheels_dir.mkdir(parents=True, exist_ok=True)

        for folder in ("build", "dist"):
            shutil.rmtree(proj_dir / folder, ignore_errors=True)
        for so_file in glob.glob(str(proj_dir / pkg_name / "_C*.so")):
            os.remove(so_file)
        for old_whl in glob.glob(str(wheels_dir / "*.whl")):
            os.remove(old_whl)

        logger.info("Compiling %s using CUTLASS at %s...", proj_name, cutlass_dir)
        _run(
            [
                sys.executable,
                "-m",
                "pip",
                "wheel",
                "--no-deps",
                "--no-build-isolation",
                "-w",
                "wheels",
                ".",
            ],
            cwd=proj_dir,
            env=build_env,
        )
        new_whls = sorted(wheels_dir.glob("*.whl"))
        if not new_whls:
            raise RuntimeError(f"Wheel compilation produced no .whl for {proj_name}")
        built_wheels.extend(new_whls)

    install_wheels(built_wheels)
    return built_wheels


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    from hybridris.engine.hf_checkpoint import HFCheckpointManager, get_runtime_env_tag

    env_tag = get_runtime_env_tag()
    logger.info("Environment tag: %s", env_tag)
    mgr = HFCheckpointManager(repo_id=args.hf_repo, local_dir="./checkpoints", enabled=True)

    ready = False
    if not args.force_rebuild:
        hf_cache = Path("/tmp/hybridris_wheels") / env_tag
        downloaded = mgr.download_wheels_for_env(hf_cache, env_tag=env_tag)
        if len(downloaded) >= 2:
            install_wheels(downloaded)
            ready = verify_cuda_extensions()

        if not ready:
            local_whls = sorted((REPO_ROOT / "third_party" / "Varlen-Gated-DeltaNet" / "wheels").glob("*.whl")) + sorted(
                (REPO_ROOT / "third_party" / "Varlen-Attention" / "wheels").glob("*.whl")
            )
            if len(local_whls) >= 2:
                logger.info("Testing pre-existing wheels in third_party/*/wheels/...")
                install_wheels(local_whls)
                ready = verify_cuda_extensions()

    if not ready:
        new_wheels = build_and_replace_wheels(max_jobs=args.max_jobs)
        if not verify_cuda_extensions():
            raise RuntimeError("Freshly compiled CUDA extensions failed verification.")
        if not args.no_upload:
            mgr.upload_wheels_for_env(new_wheels, env_tag=env_tag)

    return 0


if __name__ == "__main__":
    _rc = main()
    if _rc:
        raise SystemExit(_rc)
