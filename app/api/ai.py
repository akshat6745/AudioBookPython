"""AI feature endpoints. Steps 2-3 add /ai/recap and /ai/ask here."""

from fastapi import APIRouter, Depends

from app.api.deps import AuthenticatedUser, get_current_user
from app.services.ai import config as ai_config

router = APIRouter()


@router.get("/ai/status")
async def ai_status(caller: AuthenticatedUser = Depends(get_current_user)):
    """Which AI features the server has switched on, so the app can hide the rest."""
    return {"features": sorted(ai_config.enabled_features())}
