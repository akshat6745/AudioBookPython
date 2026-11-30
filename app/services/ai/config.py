"""Feature flags for the AI features (server-side, no app release needed)."""

from app.core.settings import settings

FEATURES = ("recap", "ask", "voices", "ambience")


def enabled_features() -> set[str]:
    raw = settings.AI_FEATURES or ""
    return {f.strip().lower() for f in raw.split(",") if f.strip().lower() in FEATURES}


def enabled(feature: str) -> bool:
    return feature in enabled_features()


def any_enabled() -> bool:
    return bool(enabled_features())
