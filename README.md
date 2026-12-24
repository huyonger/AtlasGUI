# AtlasGUI

**AtlasGUI** is an open-source, verifiable Android GUI environment, task suite, and deterministic state-diff verifier built on [MobileWorld](https://github.com/Tongyi-MAI/MobileWorld) and the [MAI-Gym](https://github.com/Tongyi-MAI/MAI-Gym) `mai-gym-mobile-use` harness.

- **GitHub (Environment + Verifier + Tasks + Harness)**: [`huyonger/AtlasGUI`](https://github.com/huyonger/AtlasGUI)
- **Hugging Face Collection**: [`AtlasGUI`](https://huggingface.co/collections/huyonger/atlasgui-6b2b20a3b432f49de28ac561)
  - Tasks: [`huyonger/AtlasGUI-Tasks`](https://huggingface.co/datasets/huyonger/AtlasGUI-Tasks)
  - Trajectories: [`huyonger/AtlasGUI-Trajectories`](https://huggingface.co/datasets/huyonger/AtlasGUI-Trajectories)
  - UI Knowledge: [`huyonger/AtlasGUI-Knowledge`](https://huggingface.co/datasets/huyonger/AtlasGUI-Knowledge)

---

## Repository Structure

```text
AtlasGUI/
├── atlasgui/
│   ├── data/
│   │   └── to_sft_steps.py        # Expands episode-level HF trajectories -> step-level SFT JSONL (`atlasgui-to-sft`)
│   ├── env/
│   │   ├── build_baseline.py      # Builds unified `atlas_base` snapshot in a MobileWorld container
│   │   ├── gen_assets.py          # Generates standalone synthetic PDF/invoice/whiteboard/log overlay assets
│   │   └── task_overlay.py        # Applies per-task isolated overlays on top of `atlas_base`
│   ├── verify/
│   │   ├── state.py               # Reads 55 structured device & backend state sources
│   │   ├── catalog.json           # State source catalog across 15 Android apps
│   │   ├── checker.py             # Deterministic code verifier (`state` & `answer` rules, zero LLM judge)
│   │   ├── cli.py                 # CLI: `python -m atlasgui.verify.cli` / `atlasgui-verify`
│   │   └── facts/                 # Bundled baseline reference assets (Mail compose ref, default cart, MM posts)
│   └── harness/
│       └── mai_gym_agent.py       # MAI-Gym `mai-gym-mobile-use` adapter for MobileWorld
├── tasks/
│   └── tasks.jsonl.gz             # 6,342 verified tasks (42,290 declarative rules)
└── tests/
    └── test_verifier.py           # Standalone schema & verifier tests
```

---

## Released Artifacts

| Artifact | Location | Scale & Verification |
|---|---|---|
| **Environment Builder & Overlays** | `atlasgui/env/` | `build_baseline.py` builds one deterministic `atlas_base` snapshot inside a standard MobileWorld Docker container (15 Android apps, fixed clock `2025-10-16 12:00 UTC`), aggregating MobileWorld's `init_state` together with the data-injection hooks of 51 public GUI-only tasks into a single unified environment state. `gen_assets.py` & `task_overlay.py` apply isolated per-task overlays (synthetic multi-page PDFs, invoices, whiteboards, emails, channels, and dynamic clocks) without mutating `atlas_base` or `init_state`. |
| **Deterministic Code Verifier** | `atlasgui/verify/` | Snapshots 55 device/backend state sources (SQLite, ContentProvider, Settings, Files, SharedPrefs, PostgreSQL) in one round trip and evaluates `state` and `answer` rules with pure code (**no LLM judge**). |
| **6,342 Verified Tasks** | `tasks/tasks.jsonl.gz` & [`huyonger/AtlasGUI-Tasks`](https://huggingface.co/datasets/huyonger/AtlasGUI-Tasks) | 6,342 tasks (5,785 train / 557 val; 6,087 offline / 255 online Chrome & Maps) with **42,290 declarative rules**. Verified offline via `atlasgui.verify`: **6,342 / 6,342 positive pass** and **6,342 / 6,342 null/empty fail**. Audited for **zero exact or near-duplicate goals** against MobileWorld-117 (see environment-sharing note below). |
| **MAI-Gym Harness Adapter** | `atlasgui/harness/mai_gym_agent.py` | Plugs MAI-Gym's `MAIGymMobileUsePolicy` (`<think>...</think>` + `<tool_call>{"name": "mobile_use", ...}</tool_call>`, `0–999` grid, `MAI_GYM_SPLIT_THINK=1`) into MobileWorld. |
| **Multi-Model Trajectories** | [`huyonger/AtlasGUI-Trajectories`](https://huggingface.co/datasets/huyonger/AtlasGUI-Trajectories) | • **`qwen`**: 4,836 `Qwen3.8-27B` trajectories (98,966 steps with `<think>` CoT + screenshots)<br>• **`teacher`**: 6,342 teacher trajectories (126,022 steps + screenshots), explicitly labeled with `source_family` / `source_model` (`GPT` / `gpt-6.2-astra`: 5,921 tasks; `Opus` / `claude-opus-5-5`: 421 tasks) |
| **UI Knowledge Q&A** | [`huyonger/AtlasGUI-Knowledge`](https://huggingface.co/datasets/huyonger/AtlasGUI-Knowledge) | 8,085 image-grounded UI Knowledge Q&A pairs across all 15 apps (1,218 unique screenshots). |

---

## Model & Benchmark Results

**AtlasGUI-27B** is an end-to-end 27B Android GUI agent fine-tuned from `Qwen3.8-27B` on synthetic AtlasGUI trajectories (SFT + preference optimization).

| Model | Base Model | Harness | Settings | MobileWorld GUI-Only (117 tasks) |
|---|---|---|---|---:|
| **AtlasGUI-27B** | `Qwen3.8-27B` | Official `general_e2e` | `max_steps=50`, `runs=1`, `num_images_in_history=3`, `temperature=0.0` | **74.4%** (87 / 117) |

---

## Goal Deduplication, Shared Environment Assets & Verification

Every task in `tasks/tasks.jsonl.gz` was audited against the official MobileWorld task suite (and specifically the 117 GUI-Only evaluation suite):

1. **Zero exact or near-duplicate goals** against MobileWorld-117 (word 1–2gram TF-IDF max cosine `< 0.50`; char 4-gram max cosine `< 0.50`).
2. **Shared underlying environment assets (important disclosure)**: to construct a rich, single-snapshot initial state (`atlas_base`), [`atlasgui/env/build_baseline.py`](atlasgui/env/build_baseline.py) combines MobileWorld's `init_state` with the data-injection hooks (`initialize_task_hook`) of 51 public MobileWorld GUI-only tasks (e.g., emails, SMS invitations, local documents/invoices/CVs, Mattermost channels, and Mall configs). Consequently, **AtlasGUI shares underlying environment fixtures/assets with MobileWorld**, and a subset of synthetic tasks operate on those shared files, messages, emails, or channels under distinct goals and workflows. Researchers evaluating models trained on AtlasGUI against MobileWorld should account for this shared-environment, in-domain asset setting.
3. **100% standalone code verification**: replayed `atlasgui.verify.cli.verify_offline` on all 6,342 tasks (`6,342 / 6,342` positive pass, `6,342 / 6,342` null fail, `0` errors).

---

## App Coverage (6,342 Tasks)

| App | Tasks | App | Tasks | App | Tasks |
|---|---:|---|---:|---|---:|
| Calendar | 1,995 | Clock | 706 | Chrome *(online)* | 271 |
| Mail | 1,990 | Mastodon | 696 | Gallery | 162 |
| Contacts | 1,880 | Mattermost | 467 | Docreader | 159 |
| Messages | 1,473 | Settings | 391 | Maps *(online)* | 20 |
| Files | 834 | Taodian | 289 | Camera | 12 |

*(Multi-app workflows are counted under each participating app.)*

---

## Quick Start

### 1. Install

```bash
pip install -e .
```

### 2. Build the `atlas_base` Environment Snapshot

Start a [MobileWorld](https://github.com/Tongyi-MAI/MobileWorld) Docker container (e.g., `mobile_world_env_0`) and run `build_baseline.py` inside it:

```bash
docker cp atlasgui/env/build_baseline.py mobile_world_env_0:/tmp/build_baseline.py
docker exec mobile_world_env_0 /app/service/.venv/bin/python3 /tmp/build_baseline.py
```

### 3. Capture State & Verify Tasks

```bash
# Capture BEFORE snapshot after loading atlas_base
atlasgui-verify --snapshot --container mobile_world_env_0 --out before.json

# ... run your agent with atlasgui/harness/mai_gym_agent.py ...

# Capture AFTER snapshot
atlasgui-verify --snapshot --container mobile_world_env_0 --out after.json

# Run deterministic verification offline
atlasgui-verify   --tasks tasks/tasks.jsonl.gz   --task-id p3_calendar_0001   --before before.json   --after after.json   --answer ""
```

### 4. Load Datasets & Export Step-Level SFT Data

`huyonger/AtlasGUI-Trajectories` is stored at the **episode level** on Hugging Face (1 row = 1 full trajectory) to avoid ~3× screenshot duplication across history windows and keep the archive flexible for RL, world-model, and custom history-length training.

Use the bundled `atlasgui-to-sft` CLI to stream directly from Hugging Face and expand episodes into standard step-level `{"messages", "images"}` JSONL (with deduplicated on-disk WebP screenshots):

```bash
# Export unhinted Qwen3.8-27B trajectories as step-level SFT data (3 history images)
atlasgui-to-sft --config qwen --split train --only-unhinted --image-retention 3 --out-dir ./sft_qwen

# Export GPT or Opus teacher trajectories separately
atlasgui-to-sft --config teacher --split train --source-family GPT --image-retention 3 --out-dir ./sft_gpt
atlasgui-to-sft --config teacher --split train --source-family Opus --image-retention 3 --out-dir ./sft_opus
```

Or load the Parquet splits directly with `datasets`:

```python
from datasets import load_dataset

tasks = load_dataset("huyonger/AtlasGUI-Tasks")
qwen_traj = load_dataset("huyonger/AtlasGUI-Trajectories", "qwen", streaming=True)
teacher_traj = load_dataset("huyonger/AtlasGUI-Trajectories", "teacher", streaming=True)
knowledge = load_dataset("huyonger/AtlasGUI-Knowledge")
```

---

## License

- **Code (`atlasgui/`, `tests/`)**: Apache-2.0 License.
- **Data (`tasks/` and the [`AtlasGUI` Hugging Face Collection](https://huggingface.co/collections/huyonger/atlasgui-6b2b20a3b432f49de28ac561))**: See each dataset card for per-subset provenance and model attribution (`Qwen3.8-27B`, `gpt-6.2-astra`, `claude-opus-5-5`).
