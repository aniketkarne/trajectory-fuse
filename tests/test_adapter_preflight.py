"""Adapter preflight must apply the same suppression seams as observe().

Every framework adapter runs ``fuse.check`` before invoking a tool and used to
raise on any non-``None`` detection. ``check`` runs the raw detectors, so the
seams that :meth:`AgentFuse.observe` applies before raising — ``allow_repeats``,
``progress_callback`` and ``recovery_policy`` — were bypassed by all four
adapters. ``allow_repeats`` is documented as the way to tolerate legitimate
polling; through an adapter it did not work at all.
"""

from __future__ import annotations

import asyncio
import builtins
import sys

import pytest

from trajectory_fuse import (
    Action,
    AgentFuse,
    DeadlockDetected,
    FuseConfig,
    RecoveryPolicy,
)
from trajectory_fuse.hashing import canonical_hash
from trajectory_fuse.integrations import (
    _preflight_raises,
    _repeat_within_tolerance,
)
from trajectory_fuse.integrations.generic import observe_call


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _poll_fuse(**kw):
    return AgentFuse(FuseConfig(allow_repeats={"poll": 100}, **kw))


def _observe_polls(fuse, n):
    for _ in range(n):
        fuse.observe(Action(tool="poll", args={}, result="pending", success=True))


class _StubModule:
    """Minimal stand-in for an optional framework module."""

    def __init__(self, **attrs):
        for k, v in attrs.items():
            setattr(self, k, v)


def _patch_import(monkeypatch, names, attrs):
    real = builtins.__import__

    def fake(name, *a, **k):
        if name in names:
            return _StubModule(**attrs)
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)


# ---------------------------------------------------------------------------
# _repeat_within_tolerance — preflight must count the full window
# ---------------------------------------------------------------------------


def test_repeat_tolerance_counts_candidate_call():
    """The candidate call counts toward the threshold, as observe() does."""
    fuse = _poll_fuse()
    fuse.config.allow_repeats = {"poll": 3}
    fuse._allow_repeats = {"poll": 3}
    _observe_polls(fuse, 2)

    # 2 in window + 1 candidate == 3 <= 3 -> tolerated
    assert _repeat_within_tolerance(fuse, "poll", {}) is True
    _observe_polls(fuse, 1)
    # 3 in window + 1 candidate == 4 > 3 -> trips
    assert _repeat_within_tolerance(fuse, "poll", {}) is False


def test_repeat_tolerance_unlisted_tool_is_false():
    fuse = AgentFuse(FuseConfig())
    _observe_polls(fuse, 2)
    assert _repeat_within_tolerance(fuse, "poll", {}) is False


def test_repeat_tolerance_zero_threshold_is_false():
    fuse = AgentFuse(FuseConfig(allow_repeats={"poll": 0}))
    _observe_polls(fuse, 2)
    assert _repeat_within_tolerance(fuse, "poll", {}) is False


def test_repeat_tolerance_different_args_break_the_run():
    fuse = _poll_fuse()
    fuse.config.allow_repeats = {"poll": 3}
    fuse._allow_repeats = {"poll": 3}
    fuse.observe(Action(tool="poll", args={"page": 1}, result="x", success=True))
    fuse.observe(Action(tool="poll", args={"page": 2}, result="x", success=True))
    assert _repeat_within_tolerance(fuse, "poll", {"page": 1}) is True


def test_repeat_tolerance_stops_at_tool_boundary():
    fuse = _poll_fuse()
    fuse.config.allow_repeats = {"poll": 3}
    fuse._allow_repeats = {"poll": 3}
    fuse.observe(Action(tool="other", args={}, result="x", success=True))
    _observe_polls(fuse, 2)
    assert _repeat_within_tolerance(fuse, "poll", {}) is True


def test_repeat_tolerance_agrees_with_observe():
    """Preflight and observe() must reach the same verdict on the same call."""
    fuse = _poll_fuse()
    fuse.config.allow_repeats = {"poll": 3}
    fuse._allow_repeats = {"poll": 3}
    _observe_polls(fuse, 2)

    detection = fuse.check("poll", {})
    assert detection is not None
    assert _preflight_raises(fuse, "poll", {}, detection) is False

    # observe() agrees: the third identical call does not raise.
    fuse.observe(Action(tool="poll", args={}, result="pending", success=True))
    assert fuse.stats.deadlocks == 0


# ---------------------------------------------------------------------------
# _preflight_raises — the suppression seams
# ---------------------------------------------------------------------------


def test_preflight_no_detection_does_not_raise():
    fuse = AgentFuse(FuseConfig())
    assert _preflight_raises(fuse, "poll", {}, None) is False


def test_preflight_allowlist_does_not_raise():
    fuse = AgentFuse(FuseConfig(allowlist=("poll",)))
    _observe_polls(fuse, 3)
    d = fuse.check("poll", {})
    assert _preflight_raises(fuse, "poll", {}, d) is False


def test_preflight_allow_repeats_does_not_raise():
    fuse = _poll_fuse()
    _observe_polls(fuse, 2)
    d = fuse.check("poll", {})
    assert d is not None
    assert _preflight_raises(fuse, "poll", {}, d) is False


def test_preflight_direct_repeat_still_raises_when_not_tolerated():
    fuse = AgentFuse(FuseConfig())
    _observe_polls(fuse, 2)
    d = fuse.check("poll", {})
    assert _preflight_raises(fuse, "poll", {}, d) is True


def test_preflight_progress_callback_suppresses_stagnation():
    fired = []
    fuse = AgentFuse(
        FuseConfig(
            cycle=type("C", (), {"direct_repeat_threshold": 99,
                                 "cycle_min_length": 99,
                                 "cycle_max_length": 99})(),
            progress_callback=lambda a, d: fired.append(d.kind),
        )
    )
    for i in range(3):
        fuse.observe(
            Action(tool="t", args={"i": i}, result="err: connection reset", success=False)
        )
    candidate = Action(tool="t", args={"i": 99}, result="err: connection reset", success=False)
    d = fuse.check_action(candidate)
    assert d is not None
    assert _preflight_raises(fuse, "t", candidate.args, d) is False
    # preflight must not have invoked the host callback.
    assert fired == []


def test_preflight_stagnation_raises_without_callback():
    fuse = AgentFuse(
        FuseConfig(
            cycle=type("C", (), {"direct_repeat_threshold": 99,
                                 "cycle_min_length": 99,
                                 "cycle_max_length": 99})()
        )
    )
    for i in range(3):
        fuse.observe(
            Action(tool="t", args={"i": i}, result="err: connection reset", success=False)
        )
    candidate = Action(tool="t", args={"i": 99}, result="err: connection reset", success=False)
    d = fuse.check_action(candidate)
    assert _preflight_raises(fuse, "t", candidate.args, d) is True


def test_check_cannot_report_stagnation_structurally():
    """``check()`` builds a synthetic action with ``success=None``.

    The stagnation detector only fires when the last action has
    ``success is False``, so a plain ``fuse.check(tool, args)`` can never
    return a stagnation detection — only :meth:`check_action` with a
    fully-built failing action can. Pinned so the adapter preflight keeps
    handling the stagnation seam via ``check_action``.
    """
    fuse = AgentFuse(
        FuseConfig(
            cycle=type("C", (), {"direct_repeat_threshold": 99,
                                 "cycle_min_length": 99,
                                 "cycle_max_length": 99})()
        )
    )
    for i in range(3):
        fuse.observe(
            Action(tool="t", args={"i": i}, result="err: connection reset", success=False)
        )
    assert fuse.check("t", {"i": 99}) is None
    failing = Action(tool="t", args={"i": 99}, result="err: connection reset", success=False)
    assert fuse.check_action(failing) is not None


def test_preflight_defers_to_recovery_policy():
    """A policy owns the raise/continue decision — preflight must not pre-empt."""
    fuse = AgentFuse(FuseConfig(), recovery_policy=RecoveryPolicy(default_disposition="continue"))
    _observe_polls(fuse, 2)
    d = fuse.check("poll", {})
    assert d is not None
    assert _preflight_raises(fuse, "poll", {}, d) is False


def test_preflight_never_resolves_the_policy(monkeypatch):
    """Preflight must stay side-effect free: host hooks are not invoked."""
    resolved = []

    class SpyPolicy(RecoveryPolicy):
        def resolve(self, action, detection):
            resolved.append(detection.kind)
            return "raise"

    fuse = AgentFuse(FuseConfig(), recovery_policy=SpyPolicy())
    _observe_polls(fuse, 2)
    d = fuse.check("poll", {})
    _preflight_raises(fuse, "poll", {}, d)
    assert resolved == []


def test_preflight_n_cycle_still_raises():
    """N-cycle has no suppression seam, so preflight must still block it."""
    fuse = AgentFuse(FuseConfig())
    for args in ({"i": 1}, {"i": 2}, {"i": 1}):
        fuse.observe(Action(tool="a" if args["i"] == 1 else "b", args=args,
                            result="x", success=True))
    d = fuse.check("b", {"i": 2})
    assert d is not None
    assert _preflight_raises(fuse, "b", {"i": 2}, d) is True


# ---------------------------------------------------------------------------
# generic.observe_call
# ---------------------------------------------------------------------------


def test_observe_call_honours_allow_repeats():
    fuse = AgentFuse(FuseConfig())
    ran = []

    def poll():
        ran.append(1)
        return "pending"

    wrapped = observe_call(fuse, "poll", poll, allow_repeats=100)
    for _ in range(6):
        wrapped()
    assert len(ran) == 6
    assert fuse.stats.deadlocks == 0


def test_observe_call_async_honours_allow_repeats():
    fuse = AgentFuse(FuseConfig())
    ran = []

    async def poll():
        ran.append(1)
        return "pending"

    wrapped = observe_call(fuse, "poll", poll, allow_repeats=100)
    for _ in range(6):
        asyncio.run(wrapped())
    assert len(ran) == 6


def test_observe_call_still_blocks_untolerated_repeat():
    fuse = AgentFuse(FuseConfig())
    ran = []
    wrapped = observe_call(fuse, "poll", lambda: ran.append(1) or "pending")
    with pytest.raises(DeadlockDetected):
        for _ in range(6):
            wrapped()
    assert len(ran) == 2  # blocked before the third call


def test_observe_call_defers_to_recovery_policy():
    fuse = AgentFuse(FuseConfig(), recovery_policy=RecoveryPolicy(default_disposition="continue"))
    ran = []
    wrapped = observe_call(fuse, "poll", lambda: ran.append(1) or "pending")
    for _ in range(4):
        wrapped()
    assert len(ran) == 4


# ---------------------------------------------------------------------------
# framework adapters — preflight must honour allow_repeats
# ---------------------------------------------------------------------------


def test_openai_agents_preflight_honours_allow_repeats(monkeypatch):
    _patch_import(monkeypatch, ("agents", "openai_agents"), {})
    import trajectory_fuse.integrations.openai_agents_adapter as oa

    fuse = _poll_fuse()
    hook = oa.openai_agents_middleware(fuse)
    for _ in range(6):
        hook({"name": "poll", "arguments": {}})
    assert fuse.stats.calls_observed == 6


def test_pydantic_ai_preflight_honours_allow_repeats(monkeypatch):
    _patch_import(monkeypatch, ("pydantic_ai",), {})
    import trajectory_fuse.integrations.pydantic_ai_adapter as pai

    fuse = _poll_fuse()
    obs = pai.pydantic_ai_middleware(fuse)
    call = {"tool_name": "poll", "args": {}}
    for _ in range(6):
        obs.on_tool_call(call)
        obs.on_tool_result(call, "pending")
    assert fuse.stats.calls_observed == 6


def test_langgraph_preflight_honours_allow_repeats(monkeypatch):
    class FakeAgentMiddleware:
        pass

    _patch_import(
        monkeypatch,
        ("langchain.agents.middleware", "langgraph.prebuilt", "langchain_core.messages"),
        {"AgentMiddleware": FakeAgentMiddleware, "AIMessage": object},
    )
    import trajectory_fuse.integrations.langgraph_adapter as lg

    fuse = _poll_fuse()
    mw = lg.langgraph_middleware(fuse)

    class Msg:
        def __init__(self, calls):
            self.tool_calls = calls

    state = {"messages": [Msg([{"name": "poll", "args": {}}])]}
    for _ in range(6):
        asyncio.run(mw.before_model(state))
        asyncio.run(mw.after_model(state))
    assert fuse.stats.calls_observed == 6


def test_adapters_still_block_untolerated_repeat(monkeypatch):
    _patch_import(monkeypatch, ("agents", "openai_agents"), {})
    import trajectory_fuse.integrations.openai_agents_adapter as oa

    fuse = AgentFuse(FuseConfig())
    hook = oa.openai_agents_middleware(fuse)
    with pytest.raises(DeadlockDetected):
        for _ in range(6):
            hook({"name": "poll", "arguments": {}})


# ---------------------------------------------------------------------------
# pydantic_ai success-flag inversion
# ---------------------------------------------------------------------------


def _observer(monkeypatch, fuse):
    _patch_import(monkeypatch, ("pydantic_ai",), {})
    import trajectory_fuse.integrations.pydantic_ai_adapter as pai

    return pai.pydantic_ai_middleware(fuse)


def test_pydantic_ai_records_success_true_for_good_result(monkeypatch):
    fuse = AgentFuse(FuseConfig())
    obs = _observer(monkeypatch, fuse)
    obs.on_tool_result({"tool_name": "s", "args": {}}, "a perfectly good result")
    assert fuse.history[-1].success is True


def test_pydantic_ai_records_success_false_for_exception(monkeypatch):
    fuse = AgentFuse(FuseConfig())
    obs = _observer(monkeypatch, fuse)
    obs.on_tool_result({"tool_name": "s", "args": {}}, ValueError("boom"))
    assert fuse.history[-1].success is False


def test_pydantic_ai_records_success_false_for_error_dict(monkeypatch):
    fuse = AgentFuse(FuseConfig())
    obs = _observer(monkeypatch, fuse)
    obs.on_tool_result({"tool_name": "s", "args": {}}, {"error": "nope"})
    assert fuse.history[-1].success is False


def test_pydantic_ai_failure_payload_is_wrapped(monkeypatch):
    fuse = AgentFuse(FuseConfig())
    obs = _observer(monkeypatch, fuse)
    obs.on_tool_result({"tool_name": "s", "args": {}}, ValueError("boom"))
    assert "error" in fuse.history[-1].result
    assert "boom" in str(fuse.history[-1].result)


def test_pydantic_ai_success_payload_is_not_wrapped(monkeypatch):
    fuse = AgentFuse(FuseConfig())
    obs = _observer(monkeypatch, fuse)
    obs.on_tool_result({"tool_name": "s", "args": {}}, {"rows": [1, 2]})
    assert fuse.history[-1].result == {"rows": [1, 2]}


def test_pydantic_ai_good_results_do_not_feed_stagnation(monkeypatch):
    """Successful calls must not be recorded as failures the detector reads."""
    fuse = AgentFuse(
        FuseConfig(
            cycle=type("C", (), {"direct_repeat_threshold": 99,
                                 "cycle_min_length": 99,
                                 "cycle_max_length": 99})()
        )
    )
    obs = _observer(monkeypatch, fuse)
    for i in range(6):
        obs.on_tool_call({"tool_name": "s", "args": {"i": i}})
        obs.on_tool_result({"tool_name": "s", "args": {"i": i}}, "identical fine output")
    assert fuse.stats.deadlocks == 0


# ---------------------------------------------------------------------------
# Chain positional construction
# ---------------------------------------------------------------------------


def test_chain_positional_list_is_the_hooks():
    from trajectory_fuse import Chain

    def a(action, detection):
        return None

    def b(action, detection):
        return "continue"

    chain = Chain([a, b])
    assert chain.hooks == [a, b]
    assert chain.on_direct_repeat is None


def test_chain_positional_list_actually_runs_hooks():
    from trajectory_fuse import Chain

    calls = []

    def first(action, detection):
        calls.append("first")
        return None

    def second(action, detection):
        calls.append("second")
        return "continue"

    fuse = AgentFuse(FuseConfig(), recovery_policy=Chain([first, second]))
    for _ in range(3):
        fuse.observe(Action(tool="t", args={"i": 1}, result="ok", success=True))
    assert calls == ["first", "second"]
    assert fuse.stats.recovery_skips == 1


def test_chain_keyword_form_still_works():
    from trajectory_fuse import Chain

    def a(action, detection):
        return "continue"

    chain = Chain(hooks=[a], default_disposition="raise")
    assert chain.hooks == [a]
    assert chain.default_disposition == "raise"


def test_chain_inherited_fields_still_settable():
    from trajectory_fuse import Chain

    def a(action, detection):
        return None

    chain = Chain([a], "continue", on_deadlock=a)
    assert chain.hooks == [a]
    assert chain.default_disposition == "continue"
    assert chain.on_deadlock is a


def test_chain_empty_defaults():
    from trajectory_fuse import Chain

    chain = Chain()
    assert chain.hooks == []
    assert chain.default_disposition == "raise"


def test_chain_default_disposition_positional():
    from trajectory_fuse import Chain

    chain = Chain([], "continue")
    assert chain.hooks == []
    assert chain.default_disposition == "continue"


# ---------------------------------------------------------------------------
# canonical_hash key collisions
# ---------------------------------------------------------------------------


def test_hash_distinguishes_int_and_str_keys():
    assert canonical_hash({1: "x"}) != canonical_hash({"1": "x"})


def test_hash_keeps_every_entry_when_keys_collide_under_str():
    from trajectory_fuse.hashing import _normalise

    out = _normalise({1: "first", "1": "second"})
    assert len(out) == 2
    assert sorted(out.values()) == ["first", "second"]


def test_hash_distinguishes_bool_and_int_keys():
    assert canonical_hash({True: "a"}) != canonical_hash({1: "a"})


def test_hash_string_keys_unchanged_from_before():
    """All-string-key payloads must keep their existing hashes (replay safety)."""
    assert canonical_hash({"a": 1, "b": 2}) == canonical_hash({"b": 2, "a": 1})
    assert len(canonical_hash({"k": "v"})) == 16


def test_hash_string_key_cannot_spoof_a_type_token():
    """A literal \\x00-prefixed string key must not collide with a real token."""
    from trajectory_fuse.hashing import _key_token

    assert _key_token("\x00int:1") != _key_token(1)


def test_hash_still_rejects_unsupported_type():
    with pytest.raises(TypeError):
        canonical_hash(object())


def test_hash_key_order_still_irrelevant_with_mixed_keys():
    a = {1: "x", "y": 2, 3.5: "z"}
    b = {3.5: "z", "y": 2, 1: "x"}
    assert canonical_hash(a) == canonical_hash(b)


# ---------------------------------------------------------------------------
# store orphan rows
# ---------------------------------------------------------------------------


def test_append_with_foreign_run_id_registers_the_run(tmp_path):
    from trajectory_fuse.store import TrajectoryStore
    from trajectory_fuse.types import TrajectoryRecord

    store = TrajectoryStore(tmp_path / "t.db")
    store.initialise("run-A")
    store.append(
        TrajectoryRecord(
            sequence=1, run_id="run-B", tool="t", args_hash="h",
            args_repr="", result_repr="", success=True, is_progress=False, extra={},
        )
    )
    assert "run-B" in store.list_runs()
    assert len(store.list_records("run-B")) == 1
    store.close()


def test_append_many_with_foreign_run_ids(tmp_path):
    from trajectory_fuse.store import TrajectoryStore
    from trajectory_fuse.types import TrajectoryRecord

    store = TrajectoryStore(tmp_path / "t.db")
    store.initialise("run-A")
    store.append_many(
        TrajectoryRecord(
            sequence=i, run_id="run-C", tool="t", args_hash="h",
            args_repr="", result_repr="", success=True, is_progress=False, extra={},
        )
        for i in range(3)
    )
    assert set(store.list_runs()) == {"run-A", "run-C"}
    store.close()


def test_append_does_not_duplicate_run_rows(tmp_path):
    from trajectory_fuse.store import TrajectoryStore
    from trajectory_fuse.types import TrajectoryRecord

    store = TrajectoryStore(tmp_path / "t.db")
    store.initialise("run-A")
    for i in range(3):
        store.append(
            TrajectoryRecord(
                sequence=i, run_id="run-A", tool="t", args_hash="h",
                args_repr="", result_repr="", success=True, is_progress=False, extra={},
            )
        )
    assert store.list_runs().count("run-A") == 1
    store.close()
