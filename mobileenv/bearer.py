"""How a bearer token travels: over https, or over http to this machine only, and never after a redirect.
"""

from __future__ import annotations

import urllib.request
from typing import Any

LOOPBACK = ("127.0.0.1", "localhost", "::1")  # a host only this machine reaches


def refuse_token_in_clear(u: Any) -> None:
    """A bearer token goes over https, or over http to this machine only; u is a urllib.parse.urlsplit result."""
    if u.scheme != "https" and not (u.scheme == "http" and u.hostname in LOOPBACK):
        raise ValueError("a token goes over https only, but to this machine")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a: Any, **kw: Any) -> None:
        return None


# What sends a token: a redirect is the 3xx error it is. urllib's own follows one with every header but the body's, the
# token too, to whatever host the answer names.
TOKEN_OPENER = urllib.request.build_opener(_NoRedirect)
