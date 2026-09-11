"""Incoming rating floors must not exclude stronger opponents."""
import pytest

from lib.config import Configuration
from lib.model import Challenge
from lib.lichess_types import ChallengeType, UserProfileType


def make_challenge(rating: int, own_rating: int | None = 2744, perf: str = "Blitz") -> Challenge:
    """Build an incoming challenge with category-specific event ratings."""
    data: ChallengeType = {
        "id": "testgame", "rated": True, "variant": {"key": "standard"},
        "perf": {"name": perf}, "speed": perf.lower(), "color": "white",
        "timeControl": {"limit": 300, "increment": 3},
        "challenger": {"name": "opponent", "rating": rating, "title": "BOT"},
        "destUser": {"name": "RustyRival", "title": "BOT"},
    }
    if own_rating is not None:
        data["destUser"]["rating"] = own_rating
    return Challenge(data, {"username": "RustyRival"})


@pytest.mark.parametrize(("rating", "accepted"), [(2343, False), (2344, True), (2345, True),
                                                  (2744, True), (3300, True), (2234, False)])
def test_incoming_rating_floor_boundaries(rating: int, accepted: bool) -> None:
    """Use the fresh event rating rather than a stale startup rating; allow stronger bots."""
    cfg = Configuration({"min_rating": 2100, "max_rating": 4000, "max_rating_drop": 400})
    stale_profile: UserProfileType = {"perfs": {"blitz": {"rating": 2700}}}
    assert make_challenge(rating).is_supported_rating(cfg, stale_profile) is accepted


@pytest.mark.parametrize(("perf", "own_rating"), [("Bullet", 2760), ("Blitz", 2744),
                                                  ("Rapid", 2780), ("Classical", 2645)])
def test_rating_floor_uses_challenged_category(perf: str, own_rating: int) -> None:
    """When the event omits our rating, only the matching profile category is used."""
    cfg = Configuration({"min_rating": 0, "max_rating": 4000, "max_rating_drop": 400})
    profile: UserProfileType = {"perfs": {perf.lower(): {"rating": own_rating},
                                         "correspondence": {"rating": 3000}}}
    assert make_challenge(own_rating - 400, None, perf).is_supported_rating(cfg, profile)
    assert not make_challenge(own_rating - 401, None, perf).is_supported_rating(cfg, profile)


def test_rating_floor_respects_existing_limits_and_default() -> None:
    """The new option is opt-in and only narrows existing filters."""
    settings = {"min_rating": 2100, "max_rating": 4000}
    cfg = Configuration(settings)
    assert make_challenge(2234).is_supported_rating(cfg, {})
    settings["max_rating_drop"] = 400
    assert not make_challenge(2234).is_supported_rating(cfg, {})
    settings["min_rating"] = 2500
    assert not make_challenge(2400).is_supported_rating(cfg, {})
    settings["max_rating"] = 3200
    assert not make_challenge(3300).is_supported_rating(cfg, {})


def test_no_own_rating_retains_absolute_floor() -> None:
    """Missing own ratings must not cause a crash or invent a rating difference."""
    cfg = Configuration({"min_rating": 2100, "max_rating": 4000, "max_rating_drop": 400})
    assert make_challenge(2234, None).is_supported_rating(cfg, {})
    assert not make_challenge(2099, None).is_supported_rating(cfg, {})
