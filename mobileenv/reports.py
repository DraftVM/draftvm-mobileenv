"""The test reports a task's command writes (xcresult's JSON, Gradle's JUnit XML, Jest's JSON), each read into
{test id: passed | failed | skipped | crashed}.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from typing import Any, Mapping

RANK = {"passed": 0, "skipped": 1, "failed": 2, "crashed": 3}
CRASH_PATTERNS = ("crashed with signal", "Test crashed", "Restarting after unexpected exit, crash, or test timeout",
                  "Process 'Gradle Test Executor", "child process exceptions", "Segmentation fault", "SIGABRT",
                  "SIGSEGV")


def _put(out: dict[str, str], tid: str, outcome: str) -> None:
    """An id seen twice keeps its worse outcome: a second report or a second test of one name never turns a failure
    into a pass (the last of two reports used to win)."""
    if tid not in out or RANK[outcome] > RANK[out[tid]]:
        out[tid] = outcome


def parse_xcresult_tests(text: str) -> dict[str, str]:
    """`xcresulttool get test-results tests --format json`: each Test Case's nodeIdentifier without its "()"."""
    out: dict[str, str] = {}

    def walk(n: Mapping[str, Any]) -> None:
        if n.get("nodeType") == "Test Case":
            tid = re.sub(r"\(\)$", "", str(n.get("nodeIdentifier") or n.get("name", "")))
            res = str(n.get("result", "")).lower()
            msgs = " ".join(str(c.get("name", "")) for c in n.get("children", []) or [])
            _put(out, tid, "crashed" if any(p in msgs for p in CRASH_PATTERNS) else
                 "passed" if res == "passed" else "skipped" if res == "skipped" else "failed")
        for c in n.get("children", []) or []:
            walk(c)

    for n in json.loads(text).get("testNodes", []):
        walk(n)
    return out


def parse_junit(files: Mapping[str, str]) -> dict[str, str]:
    """Gradle's JUnit XML, {file name: text}: `classname/name` of each testcase in TEST-<classname>.xml, the one file
    Gradle writes a class's results to; a testcase of another class there is no result of Gradle's."""
    out: dict[str, str] = {}
    for name, doc in files.items():
        cls = name.removeprefix("TEST-").removesuffix(".xml")
        for tc in ET.fromstring(doc).iter("testcase"):
            if tc.get("classname", "") != cls:
                continue
            tid = f"{cls}/{tc.get('name', '')}"
            bad = [c for c in tc if c.tag in ("failure", "error")]
            if any(p in (c.get("message", "") + (c.text or "")) for c in bad for p in CRASH_PATTERNS):
                _put(out, tid, "crashed")
            elif bad:
                _put(out, tid, "failed")
            else:
                _put(out, tid, "skipped" if tc.find("skipped") is not None else "passed")
    return out


def parse_jest_json(text: str) -> dict[str, str]:
    """`jest --json`: each assertion's fullName."""
    out: dict[str, str] = {}
    for suite in json.loads(text).get("testResults", []):
        for a in suite.get("assertionResults", []):
            st = a.get("status")
            _put(out, str(a.get("fullName", "")), "passed" if st == "passed" else "skipped" if st in (
                "pending", "skipped", "todo", "disabled") else "failed")
    return out
