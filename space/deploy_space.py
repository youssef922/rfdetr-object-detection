"""Publish the demo to Hugging Face: private weights repo + public Docker Space.

Used automatically by GitHub Actions (.github/workflows/deploy-space.yml) on every push to main,
and can also be run by hand from the repository root:

    hf auth login                       # token with *write* access
    python space/deploy_space.py --weights path/to/checkpoint_best_total.pth

What it does:
1. creates the PRIVATE model repo <user>/rfdetr-object-detection-weights (and uploads the checkpoint if given);
2. creates the PUBLIC Docker Space <user>/rfdetr-object-detection and uploads the code;
3. sets the Space variables and, if provided, the secret HF_TOKEN (a *read* token) so the Space
   can load the private weights without ever exposing them.

Environment variables (used in CI): HF_TOKEN (write token), HF_SPACE_READ_TOKEN (read token for the Space).
"""

from __future__ import annotations

import argparse
import getpass
import os
import shutil
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
CODE_FILES = ["Dockerfile", "requirements.txt", "src", "samples"]
WEIGHTS_NAME = "checkpoint_best_total.pth"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--user", default=os.getenv("HF_USER", "yous922"), help="Hugging Face username")
    parser.add_argument("--weights", type=Path, help="Local checkpoint to upload (skip to keep the current one)")
    parser.add_argument("--space", default="rfdetr-object-detection")
    parser.add_argument("--model-repo", default="rfdetr-object-detection-weights")
    args = parser.parse_args()

    api = HfApi(token=os.getenv("HF_TOKEN") or None)
    model_repo = f"{args.user}/{args.model_repo}"
    space_repo = f"{args.user}/{args.space}"

    # 1. Private weights repository
    api.create_repo(model_repo, repo_type="model", private=True, exist_ok=True)
    if args.weights:
        api.upload_file(path_or_fileobj=str(args.weights), path_in_repo=WEIGHTS_NAME, repo_id=model_repo)
        print(f"Weights uploaded to private repo {model_repo}")
    has_weights = api.file_exists(model_repo, WEIGHTS_NAME)
    if not has_weights:
        print(
            f"::warning::No {WEIGHTS_NAME} in https://huggingface.co/{model_repo} yet. "
            "Upload it there (Files -> Add file -> Upload); until then the demo runs with public COCO weights."
        )

    # 2. Public Space with the same code as the GitHub repository
    api.create_repo(space_repo, repo_type="space", space_sdk="docker", private=False, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for name in CODE_FILES:
            src = ROOT / name
            if src.is_dir():
                shutil.copytree(src, tmp_path / name, ignore=shutil.ignore_patterns("__pycache__", "*.pth"))
            else:
                shutil.copy2(src, tmp_path / name)
        shutil.copy2(ROOT / "space" / "README.md", tmp_path / "README.md")
        api.upload_folder(
            folder_path=tmp,
            repo_id=space_repo,
            repo_type="space",
            commit_message=f"Sync from GitHub {os.getenv('GITHUB_SHA', 'local')[:7]}",
        )
    print(f"Code uploaded to Space {space_repo}")

    # 3. Configuration: the read token is stored as a Space secret, never in the code
    api.add_space_variable(space_repo, "CLASS_NAMES", "clothing,book,furniture,other")
    api.add_space_variable(space_repo, "ALLOW_URL_INPUT", "false")
    if has_weights:
        api.add_space_variable(space_repo, "HF_MODEL_REPO", model_repo)
    elif _has_variable(api, space_repo):
        api.delete_space_variable(space_repo, "HF_MODEL_REPO")

    read_token = os.getenv("HF_SPACE_READ_TOKEN", "").strip()
    if not read_token and sys.stdin.isatty():
        read_token = getpass.getpass("Hugging Face READ token for the Space (input hidden, Enter to skip): ").strip()
    if read_token:
        api.add_space_secret(space_repo, "HF_TOKEN", read_token)
        print("Space secret HF_TOKEN set")
    print(f"Done: https://huggingface.co/spaces/{space_repo}")


def _has_variable(api: HfApi, space_repo: str) -> bool:
    try:
        return "HF_MODEL_REPO" in api.get_space_variables(space_repo)
    except Exception:
        return False


if __name__ == "__main__":
    main()
