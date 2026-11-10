#!/usr/bin/env python3
"""Rewrite Hugging Face model checkpoints without optimizer_states.

Default behavior is dry-run. Use --apply to upload rewritten files.

Typical usage:
    python3 experiments/scripts/rewrite_hf_checkpoints_without_optimizer_states.py --author <hf-org>

    python3 experiments/scripts/rewrite_hf_checkpoints_without_optimizer_states.py \
        --apply \
        --author <hf-org> \
        --prefix deepgoplus

    python3 experiments/scripts/rewrite_hf_checkpoints_without_optimizer_states.py \
        --apply \
        --repo-id <hf-org>/<model-repo>

--author defaults to $HF_HUB_REPO_PREFIX (the organisation profuse pushes models to).

Requirements:
- Run inside an environment that can fully load the checkpoint objects
  (typically the same env used to train them).
- Set HF_TOKEN / HUGGINGFACE_HUB_TOKEN or pass --token.
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch


@dataclass
class RewriteResult:
    repo_id: str
    path_in_repo: str
    changed: bool
    reason: str
    before_bytes: int = 0
    after_bytes: int = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Find Hugging Face model repos and remove optimizer_states from checkpoint files."
    )
    parser.add_argument(
        "--author",
        default=os.environ.get("HF_HUB_REPO_PREFIX"),
        help="HF user/org whose repos are listed (default: $HF_HUB_REPO_PREFIX). Not needed with --repo-id.",
    )
    parser.add_argument(
        "--prefix",
        default="deepgoplus",
        help="Process repos whose short name starts with this prefix (default: deepgoplus).",
    )
    parser.add_argument(
        "--repo-id",
        action="append",
        default=[],
        help="Optional explicit repo_id to process. Can be repeated.",
    )
    parser.add_argument(
        "--revision",
        default="main",
        help="HF revision/branch to read from and upload to (default: main).",
    )
    parser.add_argument(
        "--glob",
        action="append",
        default=["*.ckpt", "model.pt"],
        help="Checkpoint file glob inside each repo. Can be repeated. Default: *.ckpt and model.pt",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Optional Hugging Face cache dir.",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="HF token. Defaults to HF_TOKEN or HUGGINGFACE_HUB_TOKEN.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Actually upload rewritten checkpoints. Default is dry-run.",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip the final confirmation prompt when --apply is set.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of repos to process after filtering.",
    )
    parser.add_argument(
        "--commit-message",
        default="Remove optimizer_states from uploaded checkpoints",
        help="Commit message used for uploads.",
    )
    return parser.parse_args()


def human_bytes(size: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    value = float(size)
    for unit in units:
        if value < 1024.0 or unit == units[-1]:
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{size} B"


def get_api(token: str | None):
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:  # pragma: no cover - env dependent
        raise RuntimeError(
            "huggingface_hub is required. Install it in the current environment first."
        ) from exc
    return HfApi(token=token)


def resolve_token(explicit: str | None) -> str | None:
    if explicit:
        return explicit
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")


def resolve_repo_ids(api, author: str, prefix: str, explicit_repo_ids: list[str], limit: int | None) -> list[str]:
    if explicit_repo_ids:
        repo_ids = sorted(set(explicit_repo_ids))
    else:
        repo_ids = []
        for info in api.list_models(author=author, search=prefix):
            repo_id = getattr(info, "id", None)
            if not repo_id:
                continue
            short_name = repo_id.split("/", 1)[-1]
            if short_name.startswith(prefix):
                repo_ids.append(repo_id)
        repo_ids = sorted(set(repo_ids))

    if limit is not None:
        repo_ids = repo_ids[:limit]
    return repo_ids


def find_candidate_files(api, repo_id: str, revision: str, globs: list[str]) -> list[str]:
    files = api.list_repo_files(repo_id=repo_id, repo_type="model", revision=revision)
    matched = []
    for path_in_repo in files:
        basename = Path(path_in_repo).name
        if any(fnmatch.fnmatch(path_in_repo, pattern) or fnmatch.fnmatch(basename, pattern) for pattern in globs):
            matched.append(path_in_repo)
    return sorted(set(matched))


def download_repo_file(repo_id: str, path_in_repo: str, revision: str, token: str | None, cache_dir: str | None) -> Path:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover - env dependent
        raise RuntimeError(
            "huggingface_hub is required. Install it in the current environment first."
        ) from exc

    local_path = hf_hub_download(
        repo_id=repo_id,
        filename=path_in_repo,
        repo_type="model",
        revision=revision,
        token=token,
        cache_dir=cache_dir,
    )
    return Path(local_path)


def rewrite_checkpoint(local_path: Path, repo_id: str, path_in_repo: str) -> tuple[RewriteResult, Path | None]:
    try:
        checkpoint = torch.load(local_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        return RewriteResult(
            repo_id=repo_id,
            path_in_repo=path_in_repo,
            changed=False,
            reason=f"load failed: {exc}",
        ), None

    if not isinstance(checkpoint, dict):
        return RewriteResult(
            repo_id=repo_id,
            path_in_repo=path_in_repo,
            changed=False,
            reason=f"root object is {type(checkpoint).__name__}, not dict",
        ), None

    if "optimizer_states" not in checkpoint:
        return RewriteResult(
            repo_id=repo_id,
            path_in_repo=path_in_repo,
            changed=False,
            reason="no optimizer_states key",
        ), None

    before_bytes = local_path.stat().st_size
    checkpoint = dict(checkpoint)
    checkpoint.pop("optimizer_states", None)

    temp_dir = Path(tempfile.mkdtemp(prefix="hf_ckpt_rewrite_"))
    rewritten_path = temp_dir / Path(path_in_repo).name
    torch.save(checkpoint, rewritten_path)
    after_bytes = rewritten_path.stat().st_size

    return RewriteResult(
        repo_id=repo_id,
        path_in_repo=path_in_repo,
        changed=True,
        reason="removed optimizer_states",
        before_bytes=before_bytes,
        after_bytes=after_bytes,
    ), rewritten_path


def upload_rewritten_file(api, result: RewriteResult, rewritten_path: Path, revision: str, commit_message: str) -> None:
    api.upload_file(
        path_or_fileobj=str(rewritten_path),
        path_in_repo=result.path_in_repo,
        repo_id=result.repo_id,
        repo_type="model",
        revision=revision,
        commit_message=commit_message,
    )


def print_results(results: Iterable[RewriteResult]) -> None:
    print()
    print("Results")
    print("-------")
    total_saved = 0
    changed = 0
    for result in results:
        if result.changed:
            changed += 1
            saved = result.before_bytes - result.after_bytes
            total_saved += saved
            print(
                f"{result.repo_id} :: {result.path_in_repo} :: changed :: "
                f"{human_bytes(result.before_bytes)} -> {human_bytes(result.after_bytes)} "
                f"(saved {human_bytes(saved)})"
            )
        else:
            print(f"{result.repo_id} :: {result.path_in_repo} :: skipped :: {result.reason}")

    print()
    print(f"Changed files: {changed}")
    print(f"Total bytes saved: {total_saved} ({human_bytes(total_saved)})")


def confirm_apply(repo_ids: list[str], changed_results: list[RewriteResult]) -> None:
    print()
    print("About to upload rewritten checkpoints")
    print("------------------------------------")
    print(f"Repos: {len(repo_ids)}")
    print(f"Files to rewrite: {len(changed_results)}")
    for result in changed_results[:20]:
        saved = result.before_bytes - result.after_bytes
        print(f"{result.repo_id} :: {result.path_in_repo} :: saves {human_bytes(saved)}")
    if len(changed_results) > 20:
        print(f"... and {len(changed_results) - 20} more")

    answer = input("Type 'yes' to continue: ").strip().lower()
    if answer != "yes":
        raise SystemExit("Aborted.")


def main() -> int:
    args = parse_args()
    if not args.repo_id and not args.author:
        raise SystemExit("Pass --author (or set HF_HUB_REPO_PREFIX) or --repo-id.")
    token = resolve_token(args.token)
    api = get_api(token)

    repo_ids = resolve_repo_ids(
        api=api,
        author=args.author,
        prefix=args.prefix,
        explicit_repo_ids=args.repo_id,
        limit=args.limit,
    )
    if not repo_ids:
        raise SystemExit("No matching repos found.")

    print("Repos")
    print("-----")
    for repo_id in repo_ids:
        print(repo_id)

    results: list[RewriteResult] = []
    uploads: list[tuple[RewriteResult, Path]] = []

    for repo_id in repo_ids:
        candidate_files = find_candidate_files(
            api=api,
            repo_id=repo_id,
            revision=args.revision,
            globs=args.glob,
        )
        if not candidate_files:
            results.append(
                RewriteResult(
                    repo_id=repo_id,
                    path_in_repo="<none>",
                    changed=False,
                    reason=f"no files matched globs {args.glob}",
                )
            )
            continue

        for path_in_repo in candidate_files:
            local_path = download_repo_file(
                repo_id=repo_id,
                path_in_repo=path_in_repo,
                revision=args.revision,
                token=token,
                cache_dir=args.cache_dir,
            )
            result, rewritten_path = rewrite_checkpoint(
                local_path=local_path,
                repo_id=repo_id,
                path_in_repo=path_in_repo,
            )
            results.append(result)
            if result.changed and rewritten_path is not None:
                uploads.append((result, rewritten_path))

    print_results(results)

    if not args.apply:
        print()
        print("Dry run only. Re-run with --apply to upload rewritten checkpoints.")
        return 0

    if not token:
        raise SystemExit("A Hugging Face token is required for upload. Use --token or set HF_TOKEN.")

    changed_results = [result for result, _ in uploads]
    if not changed_results:
        print()
        print("No rewritten files to upload.")
        return 0

    if not args.yes:
        confirm_apply(repo_ids, changed_results)

    for result, rewritten_path in uploads:
        print(f"Uploading {result.repo_id} :: {result.path_in_repo}")
        upload_rewritten_file(
            api=api,
            result=result,
            rewritten_path=rewritten_path,
            revision=args.revision,
            commit_message=args.commit_message,
        )

    print()
    print("Upload complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
