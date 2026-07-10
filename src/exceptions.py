class GitHubAPIException(Exception):
    """Raised when the GitHub API returns an unexpected error."""
    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class GitHubRateLimitError(GitHubAPIException):
    """Raised when the GitHub API rate limit is exceeded."""
    def __init__(self, reset_at: int | None = None):
        super().__init__("GitHub API rate limit exceeded", status_code=403)
        self.reset_at = reset_at


class GitHubNotFoundError(GitHubAPIException):
    """Raised when a requested GitHub resource does not exist."""
    def __init__(self, resource: str):
        super().__init__(f"GitHub resource not found: {resource}", status_code=404)
        self.resource = resource
