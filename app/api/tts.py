from fastapi import APIRouter, HTTPException, Body, Depends, Request
from fastapi.responses import StreamingResponse
from app.api.deps import AuthenticatedUser, get_current_user
from app.core.rate_limit import rate_limit
from app.core.settings import settings
from app.models.schemas import TTSDualVoiceRequest
import edge_tts
import re
import asyncio
import time
from typing import Optional
import structlog

logger = structlog.get_logger()

router = APIRouter()

_tts_rate_limit = rate_limit(
    "tts",
    limit=settings.TTS_RATE_LIMIT_REQUESTS,
    window_seconds=settings.TTS_RATE_LIMIT_WINDOW_SECONDS,
)

# Cap concurrent edge-tts segment generations across the whole process.
# Why: edge-tts is rate-limited and unbounded gather() over a long chapter
# spawns 100+ websocket handshakes simultaneously, causing throttling and OOM.
_TTS_SEMAPHORE = asyncio.Semaphore(10)


async def _collect_audio_bounded(text: str, voice: str) -> bytes:
    async with _TTS_SEMAPHORE:
        return await collect_audio(text, voice)


# In-process cache for /tts-voices — edge_tts.list_voices() is a network call
# to Microsoft's voice catalog and the catalog changes rarely, so hitting it
# on every app request would add needless latency and an extra external
# dependency to the request path. Refreshed at most once per TTL.
_VOICES_CACHE: list[dict] | None = None
_VOICES_CACHE_AT: float = 0.0
_VOICES_CACHE_TTL_S = 24 * 60 * 60


@router.get("/tts-voices")
async def list_tts_voices(
    caller: AuthenticatedUser = Depends(get_current_user),
):
    """English-locale edge-tts voices, shaped for the app's voice picker.

    Mirrors the fields the on-device Kokoro picker already surfaces (name,
    gender, accent, personality/style) so both online and offline voice
    selection can share one UI, rather than the client hardcoding a
    handful of voice names.
    """
    global _VOICES_CACHE, _VOICES_CACHE_AT
    now = time.monotonic()
    if _VOICES_CACHE is not None and (now - _VOICES_CACHE_AT) < _VOICES_CACHE_TTL_S:
        return {"voices": _VOICES_CACHE}

    try:
        raw_voices = await edge_tts.list_voices()
    except Exception as e:
        logger.error("tts_voices_fetch_failed", error=str(e))
        # Serve a stale cache rather than a hard failure if we have one.
        if _VOICES_CACHE is not None:
            return {"voices": _VOICES_CACHE}
        raise HTTPException(status_code=502, detail=f"Could not fetch voice list: {str(e)}")

    voices = [
        {
            "shortName": v["ShortName"],
            "displayName": v["ShortName"].split("-")[-1].replace("Neural", "").replace("Multilingual", ""),
            "gender": v["Gender"],
            "locale": v["Locale"],
            "localeName": v["LocaleName"],
            "personalities": v.get("VoiceTag", {}).get("VoicePersonalities", []),
        }
        for v in raw_voices
        if v["Locale"].startswith("en-") and v.get("Status") == "GA"
    ]
    voices.sort(key=lambda v: (v["locale"], v["displayName"]))

    _VOICES_CACHE = voices
    _VOICES_CACHE_AT = now
    logger.info("tts_voices_refreshed", count=len(voices))
    return {"voices": voices}


async def _first_audio(speech, http: Optional[Request]) -> Optional[bytes]:
    """The first piece, or None if there is none. Gives up when the listener has
    gone (a skipped chapter): nothing else notices before the reply starts, and
    unwanted speech would keep the slots busy for others."""
    first = asyncio.ensure_future(anext(speech, None))
    tasks = {first}
    if http is not None:   # the body has been read: the next message is the hang-up
        tasks.add(asyncio.ensure_future(http.receive()))
    try:
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        if not first.done():
            raise HTTPException(status_code=499, detail="The listener has gone")
        return first.result()
    finally:
        for task in tasks:
            task.cancel()


@router.post("/tts-dual-voice")
async def text_to_speech_dual_voice_post(
    request: TTSDualVoiceRequest = Body(...),
    caller: AuthenticatedUser = Depends(_tts_rate_limit),
    http: Request = None,
):
    speech = text_to_speech_dual_voice(request.text, request.paragraphVoice, request.dialogueVoice)
    # Wait for the first audio: once the reply has started, a failure can only
    # look like an empty file.
    first = await _first_audio(speech, http)
    if first is None:
        raise HTTPException(status_code=502, detail="No audio could be made for this text")

    async def audio_generator():
        yield first
        async for chunk in speech:
            yield chunk

    return StreamingResponse(
        audio_generator(),
        media_type="audio/mp3",
        headers={
            "Content-Disposition": "attachment; filename=speech.mp3",
            "Cache-Control": "no-cache"
        }
    )

async def collect_audio(text: str, voice: str) -> bytes:
    chunks = []
    async for chunk in generate_audio(text, voice):
        chunks.append(chunk)
    return b"".join(chunks)


async def text_to_speech_dual_voice(
    text: str, paragraph_voice: str = "en-US-ChristopherNeural", dialogue_voice: str = "en-US-JennyNeural"
):
    try:
        text = re.sub(r'\*\s*\*\s*\*', "Asterisk Asterisk Asterisk", text)
        text = re.sub(
            r'\s*([^S]*?website on Google to access chapters of novels early and in the highest quality[^.]*\.)\s*',
            ' ',
            text,
            flags=re.IGNORECASE
        )

        dialogue_pattern = r'[\u201c\u201d"](.*?)[\u201c\u201d"]'
        dialogue_matches = re.finditer(dialogue_pattern, text)

        segments = []
        last_index = 0

        for match in dialogue_matches:
            start, end = match.span()

            paragraph_text = text[last_index:start].strip()
            if paragraph_text:
                segments.append((paragraph_text, paragraph_voice))

            dialogue_text = match.group(1).strip()
            if dialogue_text:
                segments.append((dialogue_text, dialogue_voice))

            last_index = end

        remaining_paragraph = text[last_index:].strip()
        if remaining_paragraph:
            segments.append((remaining_paragraph, paragraph_voice))

        logger.info("tts_start", segments=len(segments), text_length=len(text))
        t0 = time.perf_counter()

        tasks = [_collect_audio_bounded(seg_text, seg_voice) for seg_text, seg_voice in segments]
        results = await asyncio.gather(*tasks)

        # If a dialogue segment produced no audio, fall back to narrator voice
        fallback_tasks = []
        fallback_indices = []
        for i, ((seg_text, seg_voice), audio_bytes) in enumerate(zip(segments, results)):
            if not audio_bytes and seg_voice == dialogue_voice:
                logger.warning("dialogue_fallback", text_preview=seg_text[:50])
                fallback_tasks.append(_collect_audio_bounded(seg_text, paragraph_voice))
                fallback_indices.append(i)

        if fallback_tasks:
            fallback_results = await asyncio.gather(*fallback_tasks)
            results = list(results)
            for i, audio_bytes in zip(fallback_indices, fallback_results):
                results[i] = audio_bytes

        elapsed = time.perf_counter() - t0
        total_bytes = sum(len(r) for r in results)
        logger.info("tts_done", time_taken_s=round(elapsed, 2), segments=len(segments), total_bytes=total_bytes)

        for audio_bytes in results:
            if audio_bytes:
                yield audio_bytes

    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Error in dual-voice text-to-speech conversion: {str(e)}")


async def generate_audio(text: str, voice: str, max_retries: int = 3):
    if not text or text.isspace():
        text = "."
    elif re.match(r'^\W*$', text):
        text = "pause"

    for attempt in range(max_retries):
        try:
            t0 = time.perf_counter()
            communicate = edge_tts.Communicate(text, voice)

            # Kept until the attempt is complete, or a retry would repeat it.
            audio = [chunk["data"] async for chunk in communicate.stream()
                     if chunk["type"] == "audio"]

            elapsed = time.perf_counter() - t0
            if audio:
                for data in audio:
                    yield data
                logger.info("segment_done", voice=voice, text_length=len(text), duration_s=round(elapsed, 2))
                return
            else:
                logger.warning("segment_no_audio", voice=voice, text_length=len(text), attempt=attempt + 1, duration_s=round(elapsed, 2))

        except edge_tts.exceptions.NoAudioReceived as e:
            logger.warning("segment_no_audio_received", voice=voice, text_preview=text[:50], error=str(e), attempt=attempt + 1)
            if attempt == max_retries - 1:
                logger.error("segment_failed", voice=voice, text_preview=text[:50])
                return

        except Exception as e:
            logger.error("segment_error", voice=voice, text_preview=text[:50], error=str(e), attempt=attempt + 1)
            if attempt == max_retries - 1:
                raise HTTPException(status_code=500, detail=f"TTS generation failed after {max_retries} attempts: {str(e)}")

        if attempt < max_retries - 1:
            await asyncio.sleep(0.5 * (attempt + 1))
