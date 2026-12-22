"""Redaction: no credential and no personal detail leaves the host in a stored log. The same text always
redacts the same way, and redacting twice changes nothing.
"""

from __future__ import annotations

import os
import re
import socket

# Each pattern reads a character a bounded number of times, whatever the text: the candidate's code writes the log that a
# grade redacts before its reward. So a match starts only where a run of
# its characters does, or a run has its longest length, and a key with no end goes to the end of the text.
_REDACTIONS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)"),
     "[REDACTED PRIVATE KEY]"),
    (re.compile(r"(?i)\b(authorization\s*:\s*)(bearer|basic|token)\s+[^\s'\"]+"), r"\1\2 [REDACTED]"),
    (re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{8,}"), "Bearer [REDACTED]"),
    (re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "[REDACTED AWS KEY]"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{20,}\b"), "[REDACTED GITHUB TOKEN]"),
    (re.compile(r"\bdv[hms]_[A-Za-z0-9_-]{8,}"), "[REDACTED DRAFTVM TOKEN]"),
    (re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"), "[REDACTED SLACK TOKEN]"),
    (re.compile(r"\bsk-(?:ant-)?[A-Za-z0-9_-]{20,}"), "[REDACTED API KEY]"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"), "[REDACTED API KEY]"),
    (re.compile(r"(?i)(?<![A-Za-z0-9_.-])(?=[A-Za-z0-9_.-]*?(?:token|secret|password|passwd|api[_-]?key|access[_-]?key))"
                r"([A-Za-z0-9_.-]+)(\s*[=:]\s*)([\"']?)(?!\[REDACTED)[^\s\"',;]+"), r"\1\2\3[REDACTED]"),
    (re.compile(r"(?i)(?<![a-z0-9+.-])([a-z0-9+.-]+://)[^/\s:@]+:[^/\s@]+@"), r"\1[REDACTED]@"),
    (re.compile(r"[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"), "[REDACTED EMAIL]"),
    (re.compile(r"/Users/(?!Shared/)[^/\s]+"), "/Users/[user]"),
    (re.compile(r"/home/[^/\s]+"), "/home/[user]"),
    (re.compile(r"\b[A-Za-z0-9-]{1,63}\.local\b"), "[host].local"),
]


def redact(text: str) -> str:
    """The text with secrets, emails and home folders replaced; the same text always redacts the same way."""
    home = os.path.expanduser("~")
    for name in (os.path.realpath(home), home):  # a home folder that is a link; its own path can hold the link's
        if name not in ("/", "~"):
            text = text.replace(name, "~")
    host = socket.gethostname().removesuffix(".local")
    if len(host) >= 6 and host != "localhost":  # a short or generic name would take words of the log with it
        text = re.sub(rf"\b{re.escape(host)}\b", "[host]", text)
    for pattern, repl in _REDACTIONS:
        text = pattern.sub(repl, text)
    return text
