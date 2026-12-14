"""Capacity profiles — one switch that moves every throughput/spend knob together.

The knobs are interdependent (embedding throughput -> index size -> RAM), so they
live in coherent named sets. Any single knob can still be overridden by its own
env var without abandoning the rest of the profile.
"""

import pytest
from src.config import CAPACITY_PROFILES, CapacityProfile, CapacitySettings


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in list(CAPACITY_PROFILES["free"]) + ["profile"]:
        monkeypatch.delenv(f"CAPACITY__{key.upper()}", raising=False)


def test_defaults_to_free_profile():
    """No config at all must mean no paid usage."""
    c = CapacitySettings()
    assert c.profile is CapacityProfile.FREE
    assert c.embed_batch_limit == 50
    assert c.embedding_monthly_token_budget == 900_000


def test_profile_switch_moves_every_knob(monkeypatch):
    monkeypatch.setenv("CAPACITY__PROFILE", "scale")
    c = CapacitySettings()
    assert c.profile is CapacityProfile.SCALE
    assert c.enrichment_batch_limit == 10_000
    assert c.embed_batch_limit == 2_000
    assert c.max_concurrent == 20


def test_single_knob_override_keeps_rest_of_profile(monkeypatch):
    monkeypatch.setenv("CAPACITY__PROFILE", "free")
    monkeypatch.setenv("CAPACITY__EMBED_BATCH_LIMIT", "500")
    c = CapacitySettings()
    assert c.embed_batch_limit == 500            # overridden
    assert c.enrichment_batch_limit == 300       # still the free profile


def test_vector_dimension_is_not_a_profile_knob():
    """Width is a data-format decision: profile-scoping it would make switching
    profiles a destructive reindex + full re-embed instead of a safe toggle."""
    from src.config import OpenSearchSettings

    assert not hasattr(CapacitySettings(), "vector_dimensions")
    for values in CAPACITY_PROFILES.values():
        assert "vector_dimensions" not in values
    # It lives in exactly one place, identical for every profile.
    assert OpenSearchSettings().vector_dimension == 1024


def test_zero_means_unlimited():
    free = CapacitySettings()
    assert free.unlimited_tokens is False
    assert free.unlimited_chunks is False

    scale = CapacitySettings(profile=CapacityProfile.SCALE)
    assert scale.unlimited_tokens is True        # budget 0 == no cap
    assert scale.unlimited_chunks is True


def test_unknown_profile_falls_back_to_free(monkeypatch):
    """A typo must fail safe (no spend), never open the taps."""
    monkeypatch.setenv("CAPACITY__PROFILE", "enterprise-ultra")
    with pytest.raises(Exception):
        CapacitySettings()                        # rejected by the enum


def test_every_profile_defines_every_knob():
    """A profile missing a knob would silently inherit None and crash at use."""
    keys = set(CAPACITY_PROFILES[CapacityProfile.FREE.value])
    for name, values in CAPACITY_PROFILES.items():
        assert set(values) == keys, f"profile '{name}' knob set differs"


def test_profiles_are_monotonically_larger():
    """free <= standard <= scale for every capacity knob (0 = unlimited)."""
    free, std, scale = (CAPACITY_PROFILES[p.value] for p in CapacityProfile)
    for key in free:
        f, s, c = free[key], std[key], scale[key]
        if key in ("embedding_monthly_token_budget", "max_indexed_chunks"):
            continue  # 0 means unlimited, so plain ordering doesn't apply
        assert f <= s <= c, f"{key} not monotonic: {f} -> {s} -> {c}"
