"""Command-line interface for AtlasGUI state snapshotting and task verification.

Examples:
  # Capture BEFORE or AFTER snapshot from a MobileWorld container:
  python -m atlasgui.verify.cli --snapshot --container mobile_world_env_0 --out before.json

  # Verify BEFORE/AFTER snapshots offline against a task's declarative rules:
  python -m atlasgui.verify.cli --tasks tasks/tasks.jsonl.gz --task-id p3_calendar_0001 \
      --before before.json --after after.json --answer ""
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from atlasgui.verify.checker import remap_mm_ids, run_checks
from atlasgui.verify.state import Device, snapshot


def load_task(tasks_path: Path, task_id: str) -> dict:
    opener = gzip.open if tasks_path.suffix == ".gz" else open
    with opener(tasks_path, "rt", encoding="utf-8") as fp:
        for line in fp:
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("task_id") == task_id:
                return obj
    raise KeyError(f"task_id not found: {task_id}")


def verify_offline(task: dict, before: dict, after: dict, answer: str | None = None, run_dir: Path | None = None) -> dict:
    rules = remap_mm_ids(task["rules"], before)
    return run_checks(rules, before, after, answer=answer, run=run_dir, goal=task.get("goal", ""))


def main() -> None:
    ap = argparse.ArgumentParser(description="AtlasGUI state snapshot and deterministic task verifier")
    ap.add_argument("--snapshot", action="store_true", help="Capture a state snapshot from a MobileWorld container")
    ap.add_argument("--container", default="mobile_world_env_0")
    ap.add_argument("--vm", default=None, help="Optional remote SSH host (omit for local docker)")
    ap.add_argument("--user", default="ubuntu")
    ap.add_argument("--apps", default="", help="Comma-separated app names (empty = all 15 apps)")
    ap.add_argument("--out", default="", help="Output JSON path for --snapshot")
    ap.add_argument("--tasks", default="tasks/tasks.jsonl.gz")
    ap.add_argument("--task-id", default="")
    ap.add_argument("--before", default="")
    ap.add_argument("--after", default="")
    ap.add_argument("--answer", default=None)
    ap.add_argument("--run-dir", default=None)
    args = ap.parse_args()

    if args.snapshot:
        apps = [x.strip() for x in args.apps.split(",") if x.strip()] or None
        dev = Device(vm=args.vm, container=args.container, user=args.user)
        snap = snapshot(dev, apps=apps)
        out = json.dumps(snap, ensure_ascii=False)
        if args.out:
            Path(args.out).write_text(out, encoding="utf-8")
            print(f"Saved snapshot ({len(snap)} sources) -> {args.out}")
        else:
            print(out)
        return

    task = load_task(Path(args.tasks), args.task_id)
    before = json.loads(Path(args.before).read_text(encoding="utf-8"))
    after = json.loads(Path(args.after).read_text(encoding="utf-8"))
    res = verify_offline(task, before, after, answer=args.answer, run_dir=Path(args.run_dir) if args.run_dir else None)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
