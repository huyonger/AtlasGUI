"""MobileWorld agent that runs MAI-Gym's released mobile-use harness.

Use with:  mw eval --agent_type /path/to/mai_gym_mobileworld_agent.py ...

MAI-Gym's framework (the `mai-gym eval` CLI and environment manager) is not released yet;
only its agent harness is (prompt, history handling, action parser). This file plugs that
harness into MobileWorld's runner so that MobileWorld GUI-only can be run with MAI-Gym's
agent and its stated evaluation settings (max 100 steps, temperature 0.0, 3 trials).
"""
from __future__ import annotations

import asyncio
import base64
import io
import os
import sys
from pathlib import Path
from typing import Any

# MAI-Gym source lives next to this folder: <root>/MAI-Gym/src
_MAI_GYM_SRC = Path(os.environ.get("MAI_GYM_SRC", Path(__file__).resolve().parents[1] / "MAI-Gym" / "src"))
if str(_MAI_GYM_SRC) not in sys.path:
    sys.path.insert(0, str(_MAI_GYM_SRC))

from mai_gym.agents.backends.http_chat_model import HttpChatModel  # noqa: E402
from mai_gym.agents.implementations.mai_gym_mobile_use import MAIGymMobileUsePolicy  # noqa: E402
from mobile_world.agents.base import BaseAgent  # noqa: E402
from mobile_world.runtime.utils.models import JSONAction  # noqa: E402

TEMPERATURE = float(os.environ.get("MAI_GYM_TEMPERATURE", "0.0"))   # MAI-Gym App. A.4: temperature 0.0
MAX_NEW_TOKENS = int(os.environ.get("MAI_GYM_MAX_NEW_TOKENS", "2048"))
IMAGE_RETENTION = int(os.environ.get("MAI_GYM_IMAGE_RETENTION", "3"))  # policy default
ENABLE_THINKING = os.environ.get("MAI_GYM_ENABLE_THINKING")  # "true"/"false"/unset (model default)
# MAI-Gym's HttpChatModel puts "<think>COT</think>answer" back into the history as plain `content`.
# Qwen3.8's chat template reads past reasoning only from `reasoning_content`, so it renders such a turn
# as "<think>\n\n</think>\n\n<think>COT</think>answer". With SPLIT_THINK=1 every past assistant turn is
# sent as reasoning=COT, content=answer (vLLM 0.24 maps `reasoning` to the template's reasoning_content;
# it drops a `reasoning_content` key), which renders the standard "<think>\nCOT\n</think>\n\nanswer"
# (the format the model and ms-swift training use). Default 0 = MAI-Gym's released behaviour.
SPLIT_THINK = os.environ.get("MAI_GYM_SPLIT_THINK", "0") == "1"


def _split_think(message: dict[str, Any]) -> dict[str, Any]:
    content = message.get("content")
    if (message.get("role") != "assistant" or not isinstance(content, str)
            or message.get("reasoning") is not None):
        return message
    stripped = content.strip()
    if not stripped.startswith("<think>") or "</think>" not in stripped:
        return message
    cot, _, answer = stripped.partition("</think>")
    return {**message, "reasoning": cot[len("<think>"):].strip(), "content": answer.strip()}


class SplitThinkChatModel(HttpChatModel):
    """HttpChatModel that sends past reasoning in `reasoning` instead of inside `content`."""

    @staticmethod
    def _to_openai_multimodal(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [_split_think(m) for m in HttpChatModel._to_openai_multimodal(messages)]

# MAI-Gym action dict -> MobileWorld JSONAction (both use AndroidWorld action names)
_POINT = {"click", "long_press", "double_tap"}
_PLAIN = {"navigate_back", "navigate_home", "keyboard_enter", "wait"}
_TEXT = {"input_text", "answer", "ask_user"}


def _to_b64_png(image: Any) -> str:
    if isinstance(image, str):
        return image
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _to_json_action(a: dict[str, Any]) -> JSONAction:
    t = a.get("action_type", "unknown")
    if t in _POINT:
        return JSONAction(action_type=t, x=int(a["x"]), y=int(a["y"]))
    if t == "drag":
        return JSONAction(action_type="drag", start_x=int(a["start_x"]), start_y=int(a["start_y"]),
                          end_x=int(a["end_x"]), end_y=int(a["end_y"]))
    if t in _TEXT:
        return JSONAction(action_type=t, text=str(a.get("text", "")))
    if t == "open_app":
        return JSONAction(action_type="open_app", app_name=str(a.get("app_name", "")))
    if t in _PLAIN:
        return JSONAction(action_type=t)
    if t == "terminate":  # MobileWorld's MAI-UI agent maps terminate to FINISHED with the status as text
        return JSONAction(action_type="finished", text=str(a.get("status", "success")))
    return JSONAction(action_type="unknown", text=str(a.get("text", f"Unknown action: {t}")))


class MAIGymMobileWorldAgent(BaseAgent):
    def __init__(self, model_name: str, llm_base_url: str, api_key: str = "empty", **kwargs: Any):
        super().__init__()
        enable_thinking = None if ENABLE_THINKING is None else ENABLE_THINKING.lower() == "true"
        chat_cls = SplitThinkChatModel if SPLIT_THINK else HttpChatModel
        self.chat_model = chat_cls(base_url=llm_base_url, model=model_name,
                                        api_key=None if api_key in ("", "empty") else api_key,
                                        enable_thinking=enable_thinking)
        self.policy = MAIGymMobileUsePolicy(
            self.chat_model,
            {"temperature": TEMPERATURE, "max_new_tokens": MAX_NEW_TOKENS},
            image_retention=IMAGE_RETENTION,
        )

    def initialize_hook(self, instruction: str) -> None:
        self.policy.initialize(instruction)

    def predict(self, observation: dict[str, Any]) -> tuple[str, JSONAction]:
        obs = {
            "image": _to_b64_png(observation["screenshot"]),
            "tool_call": observation.get("tool_call"),
            "ask_user_response": observation.get("ask_user_response"),
        }
        action = asyncio.run(self.policy.select_action(obs))
        return self.policy.last_prediction or "", _to_json_action(action)

    def reset(self) -> None:
        self.policy.done()
