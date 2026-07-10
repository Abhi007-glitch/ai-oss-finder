import logging
import sys
from functools import lru_cache
from typing import Tuple

sys.path.insert(0, "/opt/airflow")

from src.db.factory import make_database
from src.db.interfaces.base import BaseDatabase
from src.services.github.client import GitHubAPIClient
from src.services.github.classifier import DomainClassifier
from src.services.github.factory import make_github_client
from src.services.scoring.factory import make_scorer
from src.services.scoring.scorer import CombinedScorer

logger = logging.getLogger(__name__)


def split_owner_name(full_name: str) -> Tuple[str, str] | None:
    """Split "owner/name" into its parts. Returns None if malformed.

    Used to build GraphQL `repository(owner:, name:)` lookups. GitHub handle
    rules restrict both parts to [A-Za-z0-9._-], so no GraphQL escaping is needed.
    """
    owner, _, name = full_name.partition("/")
    if not owner or not name:
        return None
    return owner, name


@lru_cache(maxsize=1)
def get_cached_services() -> Tuple[GitHubAPIClient, DomainClassifier, CombinedScorer, BaseDatabase]:
    logger.info("Initializing services (cached)")
    db = make_database()
    client = make_github_client()
    classifier = DomainClassifier()
    scorer = make_scorer()
    logger.info("All services initialized")
    return client, classifier, scorer, db
