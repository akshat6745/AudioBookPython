"""Read an EPUB in a separate process.

Parsing is pure Python and can take many seconds. On a thread it holds the
interpreter lock and slows every other request, so it gets its own low-priority
process, one at a time per server worker, which is stopped if it takes too long.

`python -m app.services.epub_process` is that process: EPUB bytes on stdin,
the pickled result of `parse_epub_content` on stdout.
"""

import asyncio
import os
import pickle
import sys
import weakref
from pathlib import Path

from app.core.settings import settings

_ROOT = Path(__file__).resolve().parents[2]
_OK = b"OK"
# One lock per event loop (tests run several).
_locks: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


class EpubTimeout(Exception):
    """Reading the book took longer than EPUB_PARSE_SECONDS."""


async def parse_epub(content: bytes):
    """`parse_epub_content(content)`, without holding up other requests."""
    lock = _locks.setdefault(asyncio.get_running_loop(), asyncio.Lock())
    async with lock:
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "app.services.epub_process",
            cwd=_ROOT,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            out, err = await asyncio.wait_for(
                process.communicate(content), settings.EPUB_PARSE_SECONDS
            )
        except asyncio.TimeoutError:
            raise EpubTimeout() from None
        finally:
            if process.returncode is None:  # too slow, or the request was cancelled
                process.kill()
                await process.wait()
    if process.returncode != 0 or not out.startswith(_OK):
        raise RuntimeError(err.decode("utf-8", "replace").strip()[-500:] or "EPUB reader stopped")
    # Written by our own code below, never by the uploader.
    return await asyncio.to_thread(pickle.loads, out[len(_OK):])


def _main() -> None:
    os.nice(10)
    out = sys.stdout.buffer
    sys.stdout = sys.stderr  # the parser prints; stdout carries only the result
    from app.services.epub_parser import parse_epub_content

    result = parse_epub_content(sys.stdin.buffer.read())
    out.write(_OK + pickle.dumps(result, protocol=pickle.HIGHEST_PROTOCOL))
    out.flush()


if __name__ == "__main__":
    _main()
