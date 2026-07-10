from functools import lru_cache

from src.config import get_settings
from src.services.scoring.scorer import CombinedScorer


@lru_cache(maxsize=1)
def make_scorer() -> CombinedScorer:
    settings = get_settings()
    return CombinedScorer(settings.scoring)
