"""MobileEnv's vocabulary: the actions a policy sends, the observation it gets back and the result of a step.
"""

from __future__ import annotations

import collections
import dataclasses
from typing import Any, Mapping

PLATFORMS = ("ios", "android")
# The API's action names.
ACTIONS = ("tap", "swipe", "type", "key", "button", "open_url", "launch", "terminate", "wait", "set_text", "scroll_to")
MAX_STEPS = 20  # a request's steps
# The screen held still this long before an observation; the API's default is 100 ms and its cap 1,000.
SETTLE_MS = 300


class MobileEnvError(Exception):
    """Infrastructure failed: the API could not be reached or refused the call."""

    def __init__(self, message: str, status: int = 0, code: str = "", retry_after_s: float = 0.0):
        super().__init__(message)
        self.status = status
        self.code = code
        self.retry_after_s = retry_after_s  # the answer's retryAfterS, else its Retry-After header


@dataclasses.dataclass
class Observation:
    """What the device showed after a reset or a step."""

    screenshot: bytes | None  # JPEG
    width: int  # the screenshot's pixels, the space of a tap's x and y
    height: int
    tree: list[dict[str, Any]]  # each element's frame is {x, y, width, height} in pixels
    app_state: str  # foreground, background, crashed, not_installed, or unknown (nothing read it)
    settled: bool
    tree_truncated: bool = False
    tree_reason: str = ""  # the API's treeReason: why the tree is empty (noElements), or was never read (unread, appHung)

    @property
    def tree_complete(self) -> bool:
        """Whether the tree is the whole screen as read: only then does an element's absence mean anything."""
        return not self.tree_truncated and self.tree_read

    @property
    def tree_read(self) -> bool:
        """Whether the app's tree was read, cut short or empty as it may be."""
        return self.tree_reason in ("", "noElements")


class StepResult(collections.namedtuple("StepResult", "observation reward terminated truncated info")):
    """Gymnasium's five: (observation, reward, terminated, truncated, info)."""


@dataclasses.dataclass
class Session:
    id: str
    live_url: str = ""
    token: str = ""  # the session token from the create: drives this session and nothing else


def validate_action(action: Mapping[str, Any] | list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The action as a list of steps, refused by name before anything is sent."""
    steps = [action] if isinstance(action, Mapping) else list(action)
    if not 1 <= len(steps) <= MAX_STEPS:
        raise ValueError(f"an action is 1 to {MAX_STEPS} steps, not {len(steps)}")
    out = []
    for i, s in enumerate(steps):
        if not isinstance(s, Mapping) or s.get("action") not in ACTIONS:
            raise ValueError(f"steps[{i}]: action must be one of {', '.join(ACTIONS)}")
        args = s.get("args", {})
        if not isinstance(args, Mapping):
            raise ValueError(f"steps[{i}].args must be an object")
        out.append({"action": s["action"], "args": dict(args)})
    return out
