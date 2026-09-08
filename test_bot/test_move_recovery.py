"""Regression tests for duplicate workers and rejected move reconciliation."""
import json
import logging
import multiprocessing.pool
import pickle
from queue import Queue
from unittest.mock import MagicMock, Mock

import chess
import chess.engine
import pytest
import yaml
from requests import Response
from requests.exceptions import HTTPError, ReadTimeout

from lib import config, engine_wrapper, lichess, lichess_bot, matchmaking
from lib.timer import seconds
from test_bot.lichess import GameStream
from test_bot.test_lichess import lichess_without_init


def rejection(status: int = 400) -> HTTPError:
    """Create a real requests error without contacting Lichess."""
    response = Response()
    response.status_code = status
    response._content = b'{"error":"Game is not in a playable state"}'
    return HTTPError("Rejected move", response=response)


@pytest.mark.parametrize("timeout_first", [False, True])
def test_move_400_is_not_reposted_and_retains_response(monkeypatch: pytest.MonkeyPatch,
                                                     caplog: pytest.LogCaptureFixture,
                                                     timeout_first: bool) -> None:
    """A rejection, including after a lost acknowledgement, must reach state reconciliation."""
    li = lichess_without_init()
    post = Mock(side_effect=([ReadTimeout("lost acknowledgement")] if timeout_first else []) + [rejection()])
    monkeypatch.setattr(li, "_api_post_once", post)
    with caplog.at_level(logging.WARNING), pytest.raises(lichess.MoveRejectedError) as caught:
        li.make_move("zzzzzzzz", chess.engine.PlayResult(chess.Move.from_uci("e7e5"), None), seconds(1))
    assert post.call_count == (2 if timeout_first else 1)
    assert caught.value.move == "e7e5"
    assert caught.value.response is not None
    assert caught.value.response.status_code == 400
    assert "Game is not in a playable state" in caplog.text
    # Worker exceptions cross a multiprocessing boundary.
    restored = pickle.loads(pickle.dumps(caught.value))
    assert restored.move == "e7e5"
    assert restored.response.status_code == 400


@pytest.mark.parametrize("status", [401, 403, 404, 429])
def test_other_client_errors_are_not_move_rejections(monkeypatch: pytest.MonkeyPatch, status: int) -> None:
    """Authentication, missing-game and rate-limit failures keep their existing policies."""
    li = lichess_without_init()
    error = rejection(status)
    post = Mock(side_effect=error)
    monkeypatch.setattr(li, "_api_post_once", post)
    with pytest.raises(HTTPError) as caught:
        li.make_move("zzzzzzzz", chess.engine.PlayResult(chess.Move.from_uci("e7e5"), None), seconds(1))
    assert caught.value is error
    assert post.call_count == 1


@pytest.mark.parametrize("reserved", [False, True])
def test_replayed_game_start_schedules_only_one_worker(reserved: bool) -> None:
    """A reserved challenge/startup slot must still start once, but replayed events must not."""
    active = {"game-one": "opponent"} if reserved else {}
    running: set[str] = set()
    args = lichess_bot.PlayGameArgsType()
    pool = Mock()
    for _ in range(2):
        lichess_bot.start_game({"type": "gameStart", "game": {"id": "game-one"}},
                               pool, args, config.Configuration({}), [], Mock(), active, [], running)
    assert pool.apply_async.call_count == 1
    assert running == {"game-one"}
    assert active == {"game-one": ""}
    assert "game_id" not in args

    lichess_bot.start_game_thread(active, "game-two", "opponent", args, pool, running)
    assert pool.apply_async.call_args_list[0].kwargs["kwds"]["game_id"] == "game-one"
    assert pool.apply_async.call_args_list[1].kwargs["kwds"]["game_id"] == "game-two"

    # The main loop releases this marker on local_game_done, permitting correspondence check-ins.
    running.remove("game-one")
    active.pop("game-one")
    lichess_bot.start_game_thread(active, "game-one", "opponent", args, pool, running)
    assert pool.apply_async.call_count == 3


def test_failed_scheduling_releases_worker_slot() -> None:
    """Pool submission failure must not leave a phantom worker behind."""
    pool = Mock()
    pool.apply_async.side_effect = RuntimeError("pool unavailable")
    active: dict[str, str] = {}
    running: set[str] = set()
    with pytest.raises(RuntimeError, match="pool unavailable"):
        lichess_bot.start_game_thread(active, "game-one", "opponent", lichess_bot.PlayGameArgsType(), pool, running)
    assert not active
    assert not running


def test_main_loop_keeps_worker_until_local_completion(monkeypatch: pytest.MonkeyPatch) -> None:
    """Control-stream replay and challenge cancellation cannot replace a live worker."""
    with open("config.yml.default") as file:
        raw = yaml.safe_load(file)
    config.insert_default_values(raw)
    raw["quit_after_all_games_finish"] = False
    li = Mock()
    li.get_ongoing_games.return_value = []
    pool = MagicMock()
    pool.__enter__.return_value = pool
    monkeypatch.setattr(multiprocessing.pool, "Pool", Mock(return_value=pool))
    matchmaker = Mock()
    monkeypatch.setattr(matchmaking, "Matchmaking", Mock(return_value=matchmaker))
    monkeypatch.setattr(lichess.stop, "terminated", False)
    monkeypatch.setattr(lichess.stop, "restart", False)
    active_snapshots: list[dict[str, str]] = []
    matchmaker.challenge.side_effect = lambda active, *_args: active_snapshots.append(active.copy())
    start = {"type": "gameStart", "game": {"id": "game-one"}}
    control_queue = Mock()
    control_queue.get.side_effect = [start, start,
                                    {"type": "challengeCanceled", "challenge": {"id": "game-one"}},
                                    start, {"type": "local_game_done", "game": {"id": "game-one"}},
                                    start, {"type": "terminated"}]
    lichess_bot.lichess_bot_main(li, {"username": "b"}, config.Configuration(raw), [], control_queue,
                                 Mock(), Mock(), Mock(), False)
    assert pool.apply_async.call_count == 2
    assert all(snapshot == {"game-one": ""} for snapshot in active_snapshots[:4])
    assert active_snapshots[4] == {}
    assert active_snapshots[5] == {"game-one": ""}


@pytest.mark.parametrize("scenario", ["ended", "accepted", "advanced", "unchanged", "forbidden"])
def test_play_game_reconciles_rejected_move(monkeypatch: pytest.MonkeyPatch, scenario: str) -> None:
    """Replay realistic stream snapshots through the full game loop without a live engine."""
    initial = json.loads(next(GameStream(Queue(), Queue()).iter_lines()))
    initial["state"]["moves"] = "e2e4"
    fresh = json.loads(json.dumps(initial))
    later = {**initial["state"], "moves": "e2e4 e7e5 g1f3 b8c6", "status": "draw"}
    if scenario == "ended":
        fresh["state"]["status"] = "draw"
    elif scenario == "accepted":
        fresh["state"]["moves"] = "e2e4 e7e5"
    elif scenario == "advanced":
        fresh["state"]["moves"] = "e2e4 e7e5 g1f3"

    old_stream = MagicMock()
    old_stream.__enter__.return_value = old_stream
    old_stream.iter_lines.return_value = iter([json.dumps(initial).encode()])
    new_stream = MagicMock()
    new_stream.__enter__.return_value = new_stream
    updates = [] if scenario == "ended" else [json.dumps(later).encode()]
    new_stream.iter_lines.return_value = iter([json.dumps(fresh).encode(), *updates, b""])
    li = Mock(baseUrl="https://lichess.org/")

    def open_stream(_game_id: str) -> MagicMock:
        if li.get_game_stream.call_count == 1:
            return old_stream
        old_stream.__exit__.assert_called_once()
        return new_stream

    li.get_game_stream.side_effect = open_stream
    engine = MagicMock()
    engine.__enter__.return_value = engine
    error = rejection(403) if scenario == "forbidden" else lichess.MoveRejectedError(
        "Rejected move", "e7e5", rejection().response)
    engine.play_move.side_effect = [error, None]
    monkeypatch.setattr(engine_wrapper, "create_engine", Mock(return_value=engine))
    monkeypatch.setattr(lichess_bot, "thread_logging_configurer", Mock())
    monkeypatch.setattr(lichess_bot, "try_get_pgn_game_record", Mock(return_value="test PGN"))
    monkeypatch.setattr(lichess_bot, "delete_takeback_record", Mock())
    monkeypatch.setattr(lichess_bot, "should_exit_game", lambda *_args: True)
    monkeypatch.setattr(lichess.stop, "terminated", False)
    monkeypatch.setattr(lichess.stop, "force_quit", False)
    with open("config.yml.default") as file:
        raw = yaml.safe_load(file)
    config.insert_default_values(raw)
    raw["rate_limiting_delay"] = 0
    control_queue = Mock()
    pgn_queue = Mock()

    def play() -> None:
        lichess_bot.play_game(li, "zzzzzzzz", control_queue, {"username": "b"}, config.Configuration(raw),
                              [], Mock(), Mock(), pgn_queue)

    if scenario in ("unchanged", "forbidden"):
        with pytest.raises(HTTPError) as caught:
            play()
        assert caught.value is error
        assert engine.play_move.call_count == 1
        assert li.get_game_stream.call_count == (1 if scenario == "forbidden" else 2)
        control_queue.put_nowait.assert_not_called()
    else:
        play()
        assert li.get_game_stream.call_count == 2
        assert engine.play_move.call_count == (2 if scenario == "advanced" else 1)
        if scenario == "advanced":
            assert engine.play_move.call_args.args[0].fen() == chess.Board(
                "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2").fen()
        assert engine.discard_last_move_commentary.call_count == (1 if scenario == "ended" else 0)
        engine.send_game_result.assert_called_once()
        control_queue.put_nowait.assert_called_once_with({"type": "local_game_done", "game": {"id": "zzzzzzzz"}})
        assert pgn_queue.put_nowait.call_args.args[0]["game"]["complete"] is True
    old_stream.__exit__.assert_called_once()
    if scenario != "forbidden":
        new_stream.__exit__.assert_called_once()
