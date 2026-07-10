from src.config import get_settings
from src.services.github.client import GitHubAPIClient


def make_github_client() -> GitHubAPIClient:
    settings = get_settings()
    return GitHubAPIClient(settings.github)
