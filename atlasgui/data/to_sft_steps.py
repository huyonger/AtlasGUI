"""Convert episode-level `huyonger/AtlasGUI-Trajectories` into step-level multimodal SFT JSONL.

Hugging Face stores `AtlasGUI-Trajectories` at the episode level (one row per task trajectory)
to avoid 3x image duplication and preserve full flexibility across history window sizes, RL,
and world-model training. This script expands episodes into standard step-level multi-turn
`{"messages": [...], "images": [...]}` JSONL rows compatible with ms-swift / LLaMA-Factory
while writing each screenshot to disk only once.

Examples:
  # Stream directly from Hugging Face and export Qwen3.8-27B unhinted step-level SFT data:
  atlasgui-to-sft --config qwen --split train --only-unhinted --image-retention 3 --out-dir ./sft_qwen

  # Export GPT teacher trajectories only:
  atlasgui-to-sft --config teacher --split train --source-family GPT --image-retention 3 --out-dir ./sft_gpt

  # Convert from local Parquet files (offline):
  atlasgui-to-sft --parquet-glob "path/to/trajectories_qwen/train-*.parquet" --out-dir ./sft_qwen
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Any, Iterable

HISTORY_IMAGE_PLACEHOLDER = "<image_collapsed>"


def episode_to_sft_steps(
    episode: dict[str, Any],
    image_paths: list[str],
    *,
    image_retention: int = 3,
    keep_metadata: bool = True,
) -> list[dict[str, Any]]:
    """Expand one episode record into step-level multi-turn SFT rows.

    Each step `t` (`0 <= t < num_steps`) includes:
      - system prompt (`mai-gym-mobile-use` format)
      - task goal user turn
      - full action history for turns `0 .. t-1`, keeping only the most recent
        `image_retention` screenshots as `<image>` and collapsing older ones to
        `<image_collapsed>` (matching `MAIGymMobileUsePolicy.keep_recent_images`)
      - supervised assistant target at turn `t`
    """
    if image_retention < 1:
        raise ValueError("image_retention must be >= 1")

    steps = json.loads(episode["steps_json"]) if isinstance(episode["steps_json"], str) else episode["steps_json"]
    if len(steps) != len(image_paths):
        raise ValueError(
            f"step/image count mismatch for {episode.get('task_id')}: {len(steps)} steps vs {len(image_paths)} images"
        )

    sys_prompt = str(episode.get("system_prompt") or "").strip()
    goal = str(episode.get("goal") or "").strip()
    out_rows: list[dict[str, Any]] = []

    for t in range(len(steps)):
        keep_from = max(0, t - image_retention + 1)
        messages: list[dict[str, str]] = []
        if sys_prompt:
            messages.append({"role": "system", "content": sys_prompt})
        messages.append({"role": "user", "content": goal})

        row_images: list[str] = []
        for j in range(t + 1):
            if j >= keep_from:
                messages.append({"role": "user", "content": "<image>"})
                row_images.append(image_paths[j])
            else:
                messages.append({"role": "user", "content": HISTORY_IMAGE_PLACEHOLDER})
            messages.append({"role": "assistant", "content": str(steps[j].get("response") or "")})

        row: dict[str, Any] = {"messages": messages, "images": row_images}
        if keep_metadata:
            row["meta"] = {
                "task_id": episode.get("task_id"),
                "step": t + 1,
                "num_steps": len(steps),
                "split": episode.get("split"),
                "harness": episode.get("harness", "mai-gym-mobile-use"),
                "source_role": episode.get("source_role"),
                "source_family": episode.get("source_family"),
                "source_model": episode.get("source_model"),
                **({"hinted": bool(episode["hinted"])} if "hinted" in episode and episode["hinted"] is not None else {}),
                "has_cot": bool(episode.get("has_cot", False)),
            }
        out_rows.append(row)
    return out_rows


def _save_episode_images(episode: dict[str, Any], images_root: Path, rel_base: Path) -> list[str]:
    """Write each step screenshot to disk once and return relative (or absolute) paths."""
    tid = str(episode["task_id"])
    ep_dir = images_root / tid
    ep_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []

    raw_imgs = episode.get("images") or []
    for idx, img in enumerate(raw_imgs, 1):
        out_file = ep_dir / f"step_{idx}.webp"
        if not out_file.exists():
            if isinstance(img, dict) and img.get("bytes") is not None:
                out_file.write_bytes(img["bytes"])
            elif hasattr(img, "save"):
                # PIL.Image.Image returned by Hugging Face `datasets`
                img.convert("RGB").save(out_file, format="WEBP", quality=90)
            else:
                raise TypeError(f"Unsupported image element type at {tid} step {idx}: {type(img)}")
        paths.append(out_file.relative_to(rel_base).as_posix())
    return paths


def _iter_episodes_from_parquet(parquet_glob: str) -> Iterable[dict[str, Any]]:
    import pyarrow.parquet as pq

    files = sorted(glob.glob(parquet_glob))
    if not files:
        raise FileNotFoundError(f"No Parquet files matched: {parquet_glob}")
    for fp in files:
        pf = pq.ParquetFile(fp)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg)
            for row in tbl.to_pylist():
                yield row


def _iter_episodes_from_hf(repo_id: str, config: str, split: str) -> Iterable[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset(repo_id, config, split=split, streaming=True)
    for row in ds:
        yield row


def convert_stream(
    episodes: Iterable[dict[str, Any]],
    out_dir: Path,
    *,
    image_retention: int = 3,
    only_unhinted: bool = False,
    source_family: str | None = None,
    source_model: str | None = None,
    max_episodes: int = 0,
    keep_metadata: bool = True,
) -> dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    images_root = out_dir / "images"
    out_jsonl = out_dir / "train.jsonl"

    n_episodes = 0
    n_steps = 0
    n_skipped = 0

    with out_jsonl.open("w", encoding="utf-8") as fp:
        for ep in episodes:
            if only_unhinted and ep.get("hinted") is True:
                n_skipped += 1
                continue
            if source_family and str(ep.get("source_family") or "").lower() != source_family.lower():
                n_skipped += 1
                continue
            if source_model and str(ep.get("source_model") or "").lower() != source_model.lower():
                n_skipped += 1
                continue

            img_paths = _save_episode_images(ep, images_root, out_dir)
            step_rows = episode_to_sft_steps(
                ep,
                img_paths,
                image_retention=image_retention,
                keep_metadata=keep_metadata,
            )
            for sr in step_rows:
                fp.write(json.dumps(sr, ensure_ascii=False) + "\n")
            n_episodes += 1
            n_steps += len(step_rows)
            if max_episodes > 0 and n_episodes >= max_episodes:
                break

    return {"episodes": n_episodes, "steps": n_steps, "skipped": n_skipped}


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Expand episode-level AtlasGUI-Trajectories into step-level multimodal SFT JSONL."
    )
    ap.add_argument("--repo-id", default="huyonger/AtlasGUI-Trajectories")
    ap.add_argument("--config", default="qwen", choices=["qwen", "teacher"])
    ap.add_argument("--split", default="train", choices=["train", "validation"])
    ap.add_argument("--parquet-glob", default="", help="Optional local Parquet glob instead of streaming from HF")
    ap.add_argument("--out-dir", required=True, help="Output directory for train.jsonl and deduplicated images/")
    ap.add_argument("--image-retention", type=int, default=3, help="Recent screenshots kept per step (default: 3)")
    ap.add_argument("--only-unhinted", action="store_true", help="Exclude hinted Qwen trajectories")
    ap.add_argument("--source-family", default="", help="Filter by source_family (e.g., Qwen, GPT, Opus)")
    ap.add_argument("--source-model", default="", help="Filter by exact source_model")
    ap.add_argument("--max-episodes", type=int, default=0, help="Optional cap on exported episodes (0 = all)")
    ap.add_argument("--no-meta", action="store_true", help="Omit `meta` field from JSONL rows")
    args = ap.parse_args()

    if args.parquet_glob:
        episodes = _iter_episodes_from_parquet(args.parquet_glob)
    else:
        episodes = _iter_episodes_from_hf(args.repo_id, args.config, args.split)

    stats = convert_stream(
        episodes,
        Path(args.out_dir),
        image_retention=args.image_retention,
        only_unhinted=args.only_unhinted,
        source_family=args.source_family or None,
        source_model=args.source_model or None,
        max_episodes=args.max_episodes,
        keep_metadata=not args.no_meta,
    )
    print(json.dumps({"out_dir": str(Path(args.out_dir).resolve()), **stats}, indent=2))


if __name__ == "__main__":
    main()
