"""Kaggle eval runs must never contact Cloudflare (D1/R2 request limits)."""
import os
import socket
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "ai_eval", "kaggle"))
os.environ.setdefault("EVAL_INPUT_ROOT", "/nonexistent")
import run_eval as R  # noqa: E402


@pytest.mark.parametrize("host", ["api.cloudflare.com", "x.r2.cloudflarestorage.com",
                                  "app.workers.dev", "API.CLOUDFLARE.COM."])
def test_cloudflare_hosts_are_blocked(host):
    n = len(R.CLOUDFLARE_BLOCKED)
    with pytest.raises(OSError, match="never contact Cloudflare"):
        socket.getaddrinfo(host, 443)
    assert len(R.CLOUDFLARE_BLOCKED) == n + 1


def test_other_hosts_still_resolve():
    assert socket.getaddrinfo("127.0.0.1", 8000)
    assert not R._guarded_getaddrinfo.__name__ == "getaddrinfo"
    # Lookalike names are not blocked.
    assert not any(h == "notcloudflare.com" for h in R.CLOUDFLARE_BLOCKED)
