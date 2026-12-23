"""Standalone verification tests for AtlasGUI package and 6,342 tasks."""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlasgui.data.to_sft_steps import HISTORY_IMAGE_PLACEHOLDER, episode_to_sft_steps
from atlasgui.verify import CATALOG, remap_mm_ids, run_checks


def test_tasks_and_catalog_integrity() -> None:
    tasks_path = ROOT / "tasks" / "tasks.jsonl.gz"
    assert tasks_path.is_file()
    catalog_ids = {s["id"] for s in CATALOG}

    count = 0
    seen_ids = set()
    with gzip.open(tasks_path, "rt", encoding="utf-8") as fp:
        for line in fp:
            obj = json.loads(line)
            tid = obj["task_id"]
            assert tid not in seen_ids, f"duplicate task_id: {tid}"
            seen_ids.add(tid)
            assert obj["goal"].strip()
            assert obj["initial_state"] == "atlas_base"
            assert obj["rules"], f"empty rules: {tid}"
            for rl in obj["rules"]:
                assert rl["type"] in ("state", "answer"), f"unsupported rule type {rl['type']} in {tid}"
                if rl.get("source"):
                    assert rl["source"] in catalog_ids, f"unknown source {rl['source']} in {tid}"
            count += 1
    assert count == 6342, f"expected 6342 tasks, got {count}"


def test_state_diff_verifier() -> None:
    rules = [
        {"id": "r1", "type": "state", "source": "settings.system", "op": "exists",
         "where": {"name": "screen_brightness"}, "expect": {"value": {"between": [3, 6]}}},
        {"id": "r2", "type": "answer", "gold": {"kind": "number", "value": 42}},
    ]
    before = {"settings.system": {"screen_brightness": {"name": "screen_brightness", "value": "120"}}}
    after = {"settings.system": {"screen_brightness": {"name": "screen_brightness", "value": "5"}}}
    assert run_checks(remap_mm_ids(rules, before), before, after, answer="42")["pass"] is True
    assert run_checks(remap_mm_ids(rules, before), before, before, answer="")["pass"] is False


def test_episode_to_sft_steps() -> None:
    ep = {
        "task_id": "demo_0001",
        "goal": "Open Settings",
        "split": "train",
        "harness": "mai-gym-mobile-use",
        "source_role": "student",
        "source_family": "Qwen",
        "source_model": "Qwen3.8-27B",
        "hinted": False,
        "has_cot": True,
        "system_prompt": "SYS",
        "steps_json": json.dumps([{"step": i, "response": f"resp_{i}"} for i in range(1, 6)]),
    }
    imgs = [f"images/demo_0001/step_{i}.webp" for i in range(1, 6)]
    rows = episode_to_sft_steps(ep, imgs, image_retention=3)
    assert len(rows) == 5
    # Step 1 (idx 0): 1 image, 0 collapsed
    assert rows[0]["images"] == imgs[:1]
    assert sum(m["content"] == HISTORY_IMAGE_PLACEHOLDER for m in rows[0]["messages"]) == 0
    # Step 5 (idx 4): last 3 images kept, first 2 collapsed
    assert rows[4]["images"] == imgs[2:5]
    assert sum(m["content"] == "<image>" for m in rows[4]["messages"]) == 3
    assert sum(m["content"] == HISTORY_IMAGE_PLACEHOLDER for m in rows[4]["messages"]) == 2
    assert rows[4]["messages"][-1]["content"] == "resp_5"


if __name__ == "__main__":
    test_tasks_and_catalog_integrity()
    test_state_diff_verifier()
    test_episode_to_sft_steps()
    print("ALL TESTS PASSED (6,342 tasks + verifier + step-level SFT converter verified)")
