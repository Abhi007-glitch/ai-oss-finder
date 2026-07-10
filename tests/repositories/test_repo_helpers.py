"""Tests for small repository-layer helpers."""

from src.repositories.repo import _clamp


def test_clamp_truncates_overlong_value():
    assert _clamp("x" * 600, 512) == "x" * 512


def test_clamp_passes_through_short_value():
    assert _clamp("short", 512) == "short"


def test_clamp_handles_none():
    assert _clamp(None, 512) is None
