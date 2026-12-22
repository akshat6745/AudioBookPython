"""Read an EPUB in a separate process.

Parsing is pure Python and can take many seconds. On a thread it holds the
interpreter lock and slows every other request, so it gets its own low-priority
process, which is stopped if it takes too long. One runs at a time on the whole
server (all its workers): a large book needs over 100 MB.

`python -m app.services.epub_process` is that process: EPUB bytes on stdin,
the pickled result of `parse_epub_content` on stdout.
"""

import asyncio
import fcntl
import os
import pickle
import sys
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path

from app.core.settings import settings

_ROOT = Path(__file__).resolve().parents[2]
_OK = b"OK"
_LOCK_FILE = Path(tempfile.gettempdir()) / "speaking-books-epub.lock"


class EpubTimeout(Exception):
    """Reading the book took longer than EPUB_PARSE_SECONDS."""


class EpubBusy(Exception):
    """Other books kept the reader busy for EPUB_PARSE_SECONDS."""


@asynccontextmanager
async def _turn():
    """Hold the lock file all server workers share. The system frees it if
    this worker dies."""
    give_up = time.monotonic() + settings.EPUB_PARSE_SECONDS
    with open(_LOCK_FILE, "a") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() > give_up:
                    raise EpubBusy() from None
                await asyncio.sleep(0.2)
        yield


async def parse_epub(book):
    """`parse_epub_content` on an open file, without holding up other requests.

    The process reads the file itself, so this one never holds its contents.
    """
    async with _turn():
        book.seek(0)
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "app.services.epub_process",
            cwd=_ROOT,
            stdin=book.fileno(),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            out, err = await asyncio.wait_for(
                process.communicate(), settings.EPUB_PARSE_SECONDS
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
