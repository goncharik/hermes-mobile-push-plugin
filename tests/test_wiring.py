"""Tests for the __init__ pipeline wiring.

Hermetic: no network. We mock the HTTP client and point the store at a tmp dir.
"""

from __future__ import annotations

import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import List

import hermes_push
from hermes_push import triggers
from hermes_push.policy import SuppressionPolicy
from hermes_push.sender import GatewaySender, HttpResponse
from hermes_push.store import TokenStore
from hermes_push.triggers import (
    PLATFORM_CURATOR,
    PLATFORM_SUBAGENT,
    TriggerDispatcher,
    current_turn_session,
    is_internal_session,
    map_approval,
)


# ---------------------------------------------------------------------------
# Pipeline: a decided-send payload reaches the sender
# ---------------------------------------------------------------------------


class _CountingSink:
    def __init__(self) -> None:
        self.sent: List[dict] = []

    def send(self, payload: dict) -> None:
        self.sent.append(payload)


def test_pipeline_sends_when_policy_allows(monkeypatch, tmp_path):
    store = TokenStore(base_dir=tmp_path)
    store.upsert(device_token="dt", apns_env="production", app_version="1")

    fake_sender = _CountingSink()
    policy = SuppressionPolicy(
        client_present=lambda _sid: False,
        device_count=lambda: len(store.list_all()),
    )

    monkeypatch.setattr(hermes_push, "_store", store)
    monkeypatch.setattr(hermes_push, "_policy", policy)
    monkeypatch.setattr(hermes_push, "_sender", fake_sender)

    payload = {"type": "approval", "session_id": "s1", "title": "t", "body": "b"}
    hermes_push._pipeline(payload)

    assert fake_sender.sent == [payload]


def test_pipeline_suppresses_when_no_devices(monkeypatch, tmp_path):
    store = TokenStore(base_dir=tmp_path)  # empty
    fake_sender = _CountingSink()
    policy = SuppressionPolicy(
        client_present=lambda _sid: False,
        device_count=lambda: len(store.list_all()),
    )
    monkeypatch.setattr(hermes_push, "_store", store)
    monkeypatch.setattr(hermes_push, "_policy", policy)
    monkeypatch.setattr(hermes_push, "_sender", fake_sender)

    hermes_push._pipeline({"type": "approval", "session_id": "s1", "title": "t", "body": "b"})
    assert fake_sender.sent == []


def test_pipeline_noop_when_unwired(monkeypatch):
    monkeypatch.setattr(hermes_push, "_policy", None)
    monkeypatch.setattr(hermes_push, "_sender", None)
    # Must not raise even with the pipeline unconfigured.
    hermes_push._pipeline({"type": "approval", "session_id": "s1", "title": "t", "body": "b"})


# ---------------------------------------------------------------------------
# The trigger types deliver through the full local pipeline
# (hook → dispatcher → _pipeline → policy → GatewaySender → gateway request).
# Approval enters via pre_approval_request, complete via post_llm_call, and
# error via on_session_end. Each produces a correct, generic gateway request
# whose top-level `type` the gateway echoes into APNs (gateway/src/apnsSend.ts).
# ---------------------------------------------------------------------------


class _RecordingHttp:
    """Captures the gateway request bodies (no socket).

    Answers the ``/register`` round-trip with a capability so the sender can
    proceed to the push, and records the PUSH bodies in ``bodies``.
    """

    def __init__(self) -> None:
        self.bodies: List[dict] = []

    def post_json(self, url: str, body: bytes, *, timeout: float) -> HttpResponse:
        if url.endswith("/register"):
            return HttpResponse(status=200, body=json.dumps({"capability": "cap-test"}))
        self.bodies.append(json.loads(body.decode("utf-8")))
        return HttpResponse(status=200, body="")


def _wire_real_pipeline(monkeypatch, tmp_path, *, http):
    """Stand up a real store+policy+sender pipeline bound to the dispatcher."""
    store = TokenStore(base_dir=tmp_path)
    store.upsert(device_token="dt", apns_env="production", app_version="1")
    policy = SuppressionPolicy(
        client_present=lambda _sid: False,  # no live client → always allow
        device_count=lambda: len(store.list_all()),
    )
    sender = GatewaySender(store=store, http_client=http, max_attempts=1, backoff_base_s=0.0)

    monkeypatch.setattr(hermes_push, "_store", store)
    monkeypatch.setattr(hermes_push, "_policy", policy)
    monkeypatch.setattr(hermes_push, "_sender", sender)
    dispatcher = TriggerDispatcher()
    dispatcher.set_sink(hermes_push._pipeline)
    return dispatcher, sender


def test_approval_trigger_delivers_through_pipeline(monkeypatch, tmp_path):
    http = _RecordingHttp()
    dispatcher, sender = _wire_real_pipeline(monkeypatch, tmp_path, http=http)

    # Approval arrives via the pre_approval_request hook (gateway surface): it
    # flows dispatcher → _pipeline → policy(allow) → sender (background executor).
    dispatcher.on_pre_approval_request(surface="gateway", session_key="sess-approval", command="x")

    # Drain the fire-and-forget executor and assert on what the DISPATCHER
    # produced — never on a payload the test re-sent itself, which would pass
    # even if the hook path emitted nothing at all.
    sender.shutdown(wait=True)

    assert http.bodies, "approval did not reach the gateway"
    req = http.bodies[-1]
    assert req["type"] == "approval"
    assert req["session_id"] == "sess-approval"
    assert req["capability"] == "cap-test"  # gateway-issued, not a shared secret
    assert "hmac" not in req


def test_complete_trigger_delivers_through_pipeline(monkeypatch, tmp_path):
    """post_llm_call → complete reaches the gateway, leaking no content."""
    http = _RecordingHttp()
    dispatcher, sender = _wire_real_pipeline(monkeypatch, tmp_path, http=http)

    # post_llm_call carries user_message / assistant_response — none may leak.
    dispatcher.on_post_llm_call(
        session_id="sx",
        user_message="SECRET CONTENT",
        assistant_response="SECRET CONTENT",
    )
    sender.shutdown(wait=True)  # drain; assert what the hook path produced

    assert http.bodies, "complete did not reach the gateway"
    req = http.bodies[-1]
    assert req["type"] == "complete"
    assert req["session_id"] == "sx"
    assert "SECRET CONTENT" not in json.dumps(req)


def test_clarify_trigger_delivers_through_pipeline(monkeypatch, tmp_path):
    """pre_tool_call(clarify) → clarify reaches the gateway, leaking no args.

    Even a near-instant turn must notify (clarify is NOT duration-gated).
    """
    http = _RecordingHttp()
    dispatcher, sender = _wire_real_pipeline(monkeypatch, tmp_path, http=http)

    # The clarify tool's args carry the question/choices — none may leak.
    dispatcher.on_pre_tool_call(
        tool_name="clarify",
        args={"question": "SECRET CONTENT", "choices": ["SECRET CONTENT"]},
        session_id="sx",
    )
    sender.shutdown(wait=True)  # drain; assert what the hook path produced

    assert http.bodies, "clarify did not reach the gateway"
    req = http.bodies[-1]
    assert req["type"] == "clarify"
    assert req["session_id"] == "sx"
    assert "SECRET CONTENT" not in json.dumps(req)


def test_clarify_non_clarify_tool_does_not_deliver(monkeypatch, tmp_path):
    """A non-clarify tool call must produce no gateway request."""
    http = _RecordingHttp()
    dispatcher, _sender = _wire_real_pipeline(monkeypatch, tmp_path, http=http)

    assert dispatcher.on_pre_tool_call(
        tool_name="shell", args={"command": "x"}, session_id="sx"
    ) is None
    assert http.bodies == []


def test_error_trigger_delivers_through_pipeline(monkeypatch, tmp_path):
    """on_session_end failure → error reaches the gateway."""
    http = _RecordingHttp()
    dispatcher, sender = _wire_real_pipeline(monkeypatch, tmp_path, http=http)

    dispatcher.on_session_end(session_id="sx", completed=False, interrupted=False)
    sender.shutdown(wait=True)  # drain; assert what the hook path produced

    assert http.bodies, "error did not reach the gateway"
    req = http.bodies[-1]
    assert req["type"] == "error"
    assert req["session_id"] == "sx"


# ---------------------------------------------------------------------------
# register() wires the full pipeline end to end
# ---------------------------------------------------------------------------


class FakeCtx:
    def __init__(self) -> None:
        self.hooks: dict[str, list] = {}

    def register_hook(self, hook_name: str, callback) -> None:
        self.hooks.setdefault(hook_name, []).append(callback)


def test_register_stands_up_store_policy_sender(monkeypatch, tmp_path):
    # register() rebinds module globals and constructs a TokenStore at the REAL
    # ~/.hermes. Isolate both: monkeypatch restores the globals at teardown (so
    # this test can't leave a live pipeline bound to the shared module-level
    # dispatcher for the rest of the session) and the store lands in tmp_path.
    from hermes_push import api
    from hermes_push.triggers import _noop_sink

    monkeypatch.setattr(hermes_push, "_store", None)
    monkeypatch.setattr(hermes_push, "_policy", None)
    monkeypatch.setattr(hermes_push, "_sender", None)
    monkeypatch.setattr(hermes_push.dispatcher, "_sink", _noop_sink)
    monkeypatch.setattr(api, "_store", None)
    monkeypatch.setattr(api, "_sender", None)
    monkeypatch.setattr(hermes_push, "TokenStore", lambda: TokenStore(base_dir=tmp_path))

    ctx = FakeCtx()
    hermes_push.register(ctx)

    assert isinstance(hermes_push._store, TokenStore)
    assert isinstance(hermes_push._policy, SuppressionPolicy)
    assert isinstance(hermes_push._sender, GatewaySender)
    # Sink is the pipeline (approval hook now flows through policy+sender).
    assert hermes_push.dispatcher._sink is hermes_push._pipeline
    # The REST module shares the same store + sender so /test reuses the pipeline.
    from hermes_push import api

    assert api.get_store() is hermes_push._store
    assert api.get_sender() is hermes_push._sender


def test_register_survives_pipeline_failure(monkeypatch):
    def boom(_ctx):
        raise RuntimeError("nope")

    monkeypatch.setattr(hermes_push, "_wire_pipeline", boom)
    ctx = FakeCtx()
    # Hooks must still register and register() must not raise.
    hermes_push.register(ctx)
    assert set(ctx.hooks) == {
        "pre_approval_request",
        "pre_tool_call",
        "pre_llm_call",
        "post_llm_call",
        "on_session_end",
    }


# ---------------------------------------------------------------------------
# Turn-start anchor + duration gate (pre_llm_call → note, complete gate)
# ---------------------------------------------------------------------------


def test_pre_llm_call_records_turn_start_then_gate(monkeypatch, tmp_path):
    """pre_llm_call notes the anchor; a short turn's complete push is gated."""
    http = _RecordingHttp()
    store = TokenStore(base_dir=tmp_path)
    store.upsert(device_token="dt", apns_env="production", app_version="1")

    fake_now = {"t": 0.0}
    policy = SuppressionPolicy(
        client_present=lambda _sid: False,
        device_count=lambda: len(store.list_all()),
        clock=lambda: fake_now["t"],
    )
    sender = GatewaySender(store=store, http_client=http, max_attempts=1, backoff_base_s=0.0)
    monkeypatch.setattr(hermes_push, "_store", store)
    monkeypatch.setattr(hermes_push, "_policy", policy)
    monkeypatch.setattr(hermes_push, "_sender", sender)

    # Turn starts at t=0.
    hermes_push._on_pre_llm_call(session_id="sd")
    # Short turn (2s) — complete is duration-gated and suppressed.
    fake_now["t"] = 2.0
    assert policy.decide(
        {"type": "complete", "session_id": "sd"}
    ).reason == "short_turn"

    # Long turn (15s) — complete passes the gate.
    hermes_push._on_pre_llm_call(session_id="sd")
    fake_now["t"] = 17.0
    assert policy.decide({"type": "complete", "session_id": "sd"}).send is True


def test_on_session_end_clears_turn_start(monkeypatch, tmp_path):
    store = TokenStore(base_dir=tmp_path)
    policy = SuppressionPolicy(
        client_present=lambda _sid: False,
        device_count=lambda: 1,
    )
    monkeypatch.setattr(hermes_push, "_store", store)
    monkeypatch.setattr(hermes_push, "_policy", policy)
    monkeypatch.setattr(hermes_push, "_sender", _CountingSink())

    policy.note_turn_start("sd")
    assert "sd" in policy._turn_starts
    hermes_push._on_session_end(session_id="sd", completed=True, interrupted=False)
    assert "sd" not in policy._turn_starts


# ---------------------------------------------------------------------------
# Per-turn clarify suppression of the trailing complete push
# (clarify push fired this turn → the >10s complete is redundant and skipped)
# ---------------------------------------------------------------------------


def _wire_clarify_suppression(monkeypatch, tmp_path):
    """A real pipeline + a controllable clock, bound to the dispatcher."""
    store = TokenStore(base_dir=tmp_path)
    store.upsert(device_token="dt", apns_env="production", app_version="1")

    fake_now = {"t": 0.0}
    policy = SuppressionPolicy(
        client_present=lambda _sid: False,
        device_count=lambda: len(store.list_all()),
        clock=lambda: fake_now["t"],
    )
    sender = _CountingSink()
    monkeypatch.setattr(hermes_push, "_store", store)
    monkeypatch.setattr(hermes_push, "_policy", policy)
    monkeypatch.setattr(hermes_push, "_sender", sender)

    dispatcher = TriggerDispatcher()
    dispatcher.set_sink(hermes_push._pipeline)
    # ``hermes_push._on_session_end`` dispatches through the MODULE-LEVEL
    # dispatcher, not the local one, so bind that sink too — otherwise these
    # tests only see session-end pushes when some earlier test happened to leave
    # the module dispatcher wired (monkeypatch restores it at teardown).
    monkeypatch.setattr(hermes_push.dispatcher, "_sink", hermes_push._pipeline)
    return dispatcher, sender, policy, fake_now


def _types(sink):
    return [p["type"] for p in sink.sent]


def test_clarify_suppresses_trailing_complete(monkeypatch, tmp_path):
    """clarify this turn, then a >10s completion → clarify sent, NO complete."""
    dispatcher, sink, _policy, now = _wire_clarify_suppression(monkeypatch, tmp_path)

    # Turn start at t=0.
    hermes_push._on_pre_llm_call(session_id="sc")
    # Clarify fires (pre_tool_call) — sent, and marks the session.
    dispatcher.on_pre_tool_call(tool_name="clarify", args={"q": "x"}, session_id="sc")
    # Turn finishes after >10s — complete would normally pass the duration gate.
    now["t"] = 15.0
    dispatcher.on_post_llm_call(session_id="sc")

    assert _types(sink) == ["clarify"], "complete must be suppressed after a clarify"


def test_complete_fires_without_clarify(monkeypatch, tmp_path):
    """No clarify, >10s → complete fires as before."""
    dispatcher, sink, _policy, now = _wire_clarify_suppression(monkeypatch, tmp_path)

    hermes_push._on_pre_llm_call(session_id="sc")
    now["t"] = 15.0
    dispatcher.on_post_llm_call(session_id="sc")

    assert _types(sink) == ["complete"]


def test_clarify_flag_resets_per_turn(monkeypatch, tmp_path):
    """A clarify in turn 1 must not suppress complete in turn 2."""
    dispatcher, sink, _policy, now = _wire_clarify_suppression(monkeypatch, tmp_path)

    # Turn 1: clarify → complete suppressed.
    hermes_push._on_pre_llm_call(session_id="sc")
    dispatcher.on_pre_tool_call(tool_name="clarify", args={"q": "x"}, session_id="sc")
    now["t"] = 15.0
    dispatcher.on_post_llm_call(session_id="sc")
    assert _types(sink) == ["clarify"]

    # Turn 2: pre_llm_call resets the flag; no clarify; >10s → complete fires.
    now["t"] = 20.0
    hermes_push._on_pre_llm_call(session_id="sc")
    now["t"] = 35.0
    dispatcher.on_post_llm_call(session_id="sc")
    assert _types(sink) == ["clarify", "complete"]


def test_suppressed_clarify_does_not_suppress_complete(monkeypatch, tmp_path):
    """A clarify dropped by the policy (no devices) must NOT suppress complete."""
    store = TokenStore(base_dir=tmp_path)  # no devices registered
    fake_now = {"t": 0.0}
    policy = SuppressionPolicy(
        client_present=lambda _sid: False,
        device_count=lambda: len(store.list_all()),  # 0 → clarify suppressed
        clock=lambda: fake_now["t"],
    )
    sink = _CountingSink()
    monkeypatch.setattr(hermes_push, "_store", store)
    monkeypatch.setattr(hermes_push, "_policy", policy)
    monkeypatch.setattr(hermes_push, "_sender", sink)
    dispatcher = TriggerDispatcher()
    dispatcher.set_sink(hermes_push._pipeline)

    hermes_push._on_pre_llm_call(session_id="sc")
    # Clarify decided NOT to send (no devices) → must not mark the session.
    dispatcher.on_pre_tool_call(tool_name="clarify", args={"q": "x"}, session_id="sc")
    assert policy.clarify_notified("sc") is False

    # Register a device, then a >10s complete still fires (clarify never went out).
    store.upsert(device_token="dt", apns_env="production", app_version="1")
    fake_now["t"] = 15.0
    dispatcher.on_post_llm_call(session_id="sc")
    assert _types(sink) == ["complete"]


# ---------------------------------------------------------------------------
# Subagent filtering, wired end to end (hermes-mobile #64)
# ---------------------------------------------------------------------------
#
# delegate_task runs each subagent as its own AIAgent with platform=PLATFORM_SUBAGENT
# and its own session_id, firing the same hooks as a real turn while the parent
# turn is still running. None of that may reach the sender, and none of it may
# disturb the parent's turn-start anchor or approval turn-tracker.


def _sids(sink):
    return [p["session_id"] for p in sink.sent]


def test_subagent_pre_llm_call_sets_no_anchor_and_no_tracker(monkeypatch, tmp_path):
    """A child's turn start owns no policy anchor and no turn-tracker entry."""
    _dispatcher, _sink, policy, _now = _wire_clarify_suppression(monkeypatch, tmp_path)

    # Parent turn starts, then delegates to a child.
    hermes_push._on_pre_llm_call(session_id="parent")
    hermes_push._on_pre_llm_call(session_id="child-1", platform=PLATFORM_SUBAGENT)

    assert "child-1" not in policy._turn_starts  # no duration anchor for a child
    assert "parent" in policy._turn_starts  # parent's anchor untouched
    assert current_turn_session() == "parent"  # NOT "child-1"
    assert is_internal_session("child-1") is True  # registered for pre_tool_call


def test_subagent_turn_emits_exactly_one_parent_complete(monkeypatch, tmp_path):
    """parent start → child start/tools/complete/end → parent complete = 1 push."""
    dispatcher, sink, _policy, now = _wire_clarify_suppression(monkeypatch, tmp_path)

    hermes_push._on_pre_llm_call(session_id="parent")

    # The delegated child: full turn lifecycle, and a long one at that.
    hermes_push._on_pre_llm_call(session_id="child-1", platform=PLATFORM_SUBAGENT)
    dispatcher.on_pre_tool_call(tool_name="shell", args={"command": "x"}, session_id="child-1")
    now["t"] = 30.0
    dispatcher.on_post_llm_call(session_id="child-1", platform=PLATFORM_SUBAGENT)
    hermes_push._on_session_end(
        session_id="child-1", completed=True, interrupted=False, platform=PLATFORM_SUBAGENT
    )

    # The parent turn finishes afterwards.
    now["t"] = 45.0
    dispatcher.on_post_llm_call(session_id="parent", platform="gateway")

    assert _types(sink) == ["complete"]
    assert _sids(sink) == ["parent"]


def test_subagent_end_keeps_parent_turn_tracker_for_approval(monkeypatch, tmp_path):
    """The child's session end must not strand the parent's approval correlation."""
    dispatcher, sink, policy, _now = _wire_clarify_suppression(monkeypatch, tmp_path)

    hermes_push._on_pre_llm_call(session_id="parent")
    hermes_push._on_pre_llm_call(session_id="child-1", platform=PLATFORM_SUBAGENT)
    hermes_push._on_session_end(
        session_id="child-1", completed=True, interrupted=False, platform=PLATFORM_SUBAGENT
    )

    assert current_turn_session() == "parent"  # tracker survived the child's end
    assert "parent" in policy._turn_starts  # so did the parent's anchor
    assert is_internal_session("child-1") is False  # registry pruned

    # The parent then hits an approval, which carries only a source-derived key.
    dispatcher.on_pre_approval_request(surface="gateway", session_key="Kx", command="rm")
    assert _types(sink) == ["approval"]
    assert _sids(sink) == ["parent"]


def test_subagent_error_emits_nothing(monkeypatch, tmp_path):
    """A genuine child failure is the parent's problem — no error push."""
    _dispatcher, sink, _policy, _now = _wire_clarify_suppression(monkeypatch, tmp_path)

    hermes_push._on_pre_llm_call(session_id="parent")
    hermes_push._on_pre_llm_call(session_id="child-1", platform=PLATFORM_SUBAGENT)
    hermes_push._on_session_end(
        session_id="child-1", completed=False, interrupted=False, platform=PLATFORM_SUBAGENT
    )

    assert sink.sent == []


def test_parent_error_still_emits(monkeypatch, tmp_path):
    """The parent's own failure still pushes, after and despite a child's."""
    _dispatcher, sink, _policy, _now = _wire_clarify_suppression(monkeypatch, tmp_path)

    hermes_push._on_pre_llm_call(session_id="parent")
    hermes_push._on_pre_llm_call(session_id="child-1", platform=PLATFORM_SUBAGENT)
    hermes_push._on_session_end(
        session_id="child-1", completed=False, interrupted=False, platform=PLATFORM_SUBAGENT
    )
    hermes_push._on_session_end(
        session_id="parent", completed=False, interrupted=False, platform="gateway"
    )

    assert _types(sink) == ["error"]
    assert _sids(sink) == ["parent"]


def test_old_agent_pre_llm_call_without_platform_unchanged(monkeypatch, tmp_path):
    """No ``platform`` kwarg anywhere (older agents) → today's exact behaviour."""
    dispatcher, sink, policy, now = _wire_clarify_suppression(monkeypatch, tmp_path)

    hermes_push._on_pre_llm_call(session_id="sd")
    assert "sd" in policy._turn_starts
    assert current_turn_session() == "sd"
    assert is_internal_session("sd") is False

    now["t"] = 15.0
    dispatcher.on_post_llm_call(session_id="sd")
    assert _types(sink) == ["complete"]

    hermes_push._on_session_end(session_id="sd", completed=True, interrupted=False)
    assert "sd" not in policy._turn_starts
    assert current_turn_session() == ""


def test_old_agent_clarify_and_approval_path_unchanged(monkeypatch, tmp_path):
    """The other two triggers on the old-agent path (no ``platform``) too.

    Complements the complete/error coverage above: a clarify still pushes and
    still suppresses the trailing complete, and an approval still correlates via
    the turn tracker rather than the ``session_key`` fallback.
    """
    dispatcher, sink, _policy, now = _wire_clarify_suppression(monkeypatch, tmp_path)

    hermes_push._on_pre_llm_call(session_id="sd")
    dispatcher.on_pre_approval_request(surface="gateway", session_key="Kx", command="rm")
    dispatcher.on_pre_tool_call(tool_name="clarify", args={"q": "x"}, session_id="sd")
    now["t"] = 15.0
    dispatcher.on_post_llm_call(session_id="sd")

    assert _types(sink) == ["approval", "clarify"]  # complete suppressed by clarify
    assert _sids(sink) == ["sd", "sd"]  # approval used the tracker, not "Kx"


def test_hook_handlers_resolve_a_session_key_only_event(monkeypatch, tmp_path):
    """Both ``__init__`` handlers resolve the id via ``triggers.hook_session_id``.

    They must reach the mappers' verdict on every kwarg shape the mappers
    accept — including ``session_key`` without ``session_id`` — or a fork
    identified by one half is a real turn to the other (the bug the shared
    helper exists to prevent).
    """
    _dispatcher, sink, policy, _now = _wire_clarify_suppression(monkeypatch, tmp_path)

    # A fork whose events carry only session_key: registered, no anchor.
    hermes_push._on_pre_llm_call(session_key="child-1", platform=PLATFORM_SUBAGENT)
    assert is_internal_session("child-1") is True
    assert "child-1" not in policy._turn_starts

    # A real turn's session_key-only start still owns the anchor + tracker.
    hermes_push._on_pre_llm_call(session_key="parent")
    assert "parent" in policy._turn_starts
    assert current_turn_session() == "parent"

    # The fork's end (``platform`` omitted) is recognised from the registry: no
    # error push, no parent teardown, entry pruned.
    hermes_push._on_session_end(session_key="child-1", completed=False, interrupted=False)
    assert sink.sent == []
    assert is_internal_session("child-1") is False
    assert current_turn_session() == "parent"
    assert "parent" in policy._turn_starts

    # …and the parent's own session_key-only end does run the teardown.
    hermes_push._on_session_end(session_key="parent", completed=True, interrupted=False)
    assert "parent" not in policy._turn_starts
    assert current_turn_session() == ""


def test_every_fork_decision_is_logged(monkeypatch, tmp_path, caplog):
    """A vanished push must leave a trace — id only, never content.

    Fork filtering is the one path that silently drops whole classes of pushes,
    so each decision logs at DEBUG like every other verdict in the plugin
    (``_approval_session_id``'s id source, ``_pipeline``'s suppressions).
    """
    dispatcher, sink, _policy, now = _wire_clarify_suppression(monkeypatch, tmp_path)
    hermes_push._on_pre_llm_call(session_id="parent")

    with caplog.at_level(logging.DEBUG):
        hermes_push._on_pre_llm_call(session_id="child-1", platform=PLATFORM_SUBAGENT)
        now["t"] = 30.0
        dispatcher.on_post_llm_call(session_id="child-1", platform=PLATFORM_SUBAGENT)
        dispatcher.on_pre_tool_call(
            tool_name="clarify",
            args={"question": "SECRET-QUESTION"},
            session_id="child-1",
        )
        hermes_push._on_session_end(
            session_id="child-1", completed=False, interrupted=False
        )

    text = caplog.text
    assert "internal fork session registered (session_id=child-1)" in text
    assert "suppressed complete for internal fork (session_id=child-1, signal=platform)" in text
    assert "suppressed clarify for internal fork (session_id=child-1, signal=registry)" in text
    assert "suppressed error for internal fork (session_id=child-1, signal=registry)" in text
    assert "skipped parent teardown for internal fork (session_id=child-1)" in text
    assert "SECRET-QUESTION" not in text  # privacy rule holds in the logs too
    assert sink.sent == []


def test_subagent_end_without_platform_kwarg_still_spares_the_parent(monkeypatch, tmp_path):
    """The registry half of ``_on_session_end``'s subagent test (``or`` branch).

    A child whose END omits ``platform`` is still recognised from the registry
    (armed by its ``pre_llm_call``): no push, no parent teardown, entry pruned.
    """
    dispatcher, sink, policy, _now = _wire_clarify_suppression(monkeypatch, tmp_path)

    hermes_push._on_pre_llm_call(session_id="parent")
    hermes_push._on_pre_llm_call(session_id="child-1", platform=PLATFORM_SUBAGENT)
    hermes_push._on_session_end(session_id="child-1", completed=False, interrupted=False)

    assert sink.sent == []  # no error push for the child
    assert current_turn_session() == "parent"  # parent tracker intact
    assert "parent" in policy._turn_starts  # parent anchor intact
    assert is_internal_session("child-1") is False  # registry pruned

    # The parent's own approval still lands on the parent chat.
    dispatcher.on_pre_approval_request(surface="gateway", session_key="Kx", command="rm")
    assert _sids(sink) == ["parent"]


def test_subagent_pushes_never_reach_the_real_gateway_sender(monkeypatch, tmp_path):
    """End to end through the REAL GatewaySender: only the parent hits the wire.

    ``_CountingSink`` above proves ``sender.send`` is never *called*; this drives
    the actual sender + HTTP client (drained via ``shutdown(wait=True)``) so the
    assertion is about gateway requests, not a stand-in. Non-vacuous by
    construction: the parent's own complete DOES appear in the same recording.
    """
    http = _RecordingHttp()
    store = TokenStore(base_dir=tmp_path)
    store.upsert(device_token="dt", apns_env="production", app_version="1")

    fake_now = {"t": 0.0}
    policy = SuppressionPolicy(
        client_present=lambda _sid: False,
        device_count=lambda: len(store.list_all()),
        clock=lambda: fake_now["t"],
    )
    sender = GatewaySender(store=store, http_client=http, max_attempts=1, backoff_base_s=0.0)
    monkeypatch.setattr(hermes_push, "_store", store)
    monkeypatch.setattr(hermes_push, "_policy", policy)
    monkeypatch.setattr(hermes_push, "_sender", sender)
    dispatcher = TriggerDispatcher()
    dispatcher.set_sink(hermes_push._pipeline)

    # Parent turn starts, delegates a long-running child that completes AND fails.
    hermes_push._on_pre_llm_call(session_id="parent")
    hermes_push._on_pre_llm_call(session_id="child-1", platform=PLATFORM_SUBAGENT)
    dispatcher.on_pre_tool_call(tool_name="shell", args={"command": "x"}, session_id="child-1")
    fake_now["t"] = 30.0
    dispatcher.on_post_llm_call(session_id="child-1", platform=PLATFORM_SUBAGENT)
    hermes_push._on_session_end(
        session_id="child-1", completed=False, interrupted=False, platform=PLATFORM_SUBAGENT
    )
    # Then the parent's own turn ends, well past the duration gate.
    fake_now["t"] = 45.0
    dispatcher.on_post_llm_call(session_id="parent", platform="gateway")

    sender.shutdown(wait=True)  # drain the fire-and-forget executor

    assert [b["type"] for b in http.bodies] == ["complete"]
    assert [b["session_id"] for b in http.bodies] == ["parent"]


def test_turn_tracker_never_holds_a_child_id_at_any_point(monkeypatch, tmp_path):
    """Criterion: the approval turn-tracker never holds a subagent session id.

    Walks the realistic hook order for a parent that delegates two children (one
    of them nested inside the other's lifetime) and asserts the invariant after
    EVERY hook, not just at the end — an approval can fire at any of these
    moments and must land on the parent chat.
    """
    dispatcher, _sink, _policy, now = _wire_clarify_suppression(monkeypatch, tmp_path)
    children = {"child-1", "child-2"}

    def step(fn, *args, **kwargs):
        fn(*args, **kwargs)
        # Asserting only "not a child id" would pass on an EMPTY tracker, i.e. a
        # regression that WIPES the parent mid-turn. Pin the positive value.
        assert current_turn_session() == "parent", f"tracker lost after {fn.__name__}"
        assert current_turn_session() not in children, f"tracker leaked after {fn.__name__}"

    step(hermes_push._on_pre_llm_call, session_id="parent")
    step(dispatcher.on_pre_tool_call, tool_name="delegate_task", args={}, session_id="parent")

    step(hermes_push._on_pre_llm_call, session_id="child-1", platform=PLATFORM_SUBAGENT)
    step(dispatcher.on_pre_tool_call, tool_name="shell", args={}, session_id="child-1")
    step(hermes_push._on_pre_llm_call, session_id="child-2", platform=PLATFORM_SUBAGENT)
    step(dispatcher.on_pre_tool_call, tool_name="read_file", args={}, session_id="child-2")
    step(dispatcher.on_pre_tool_call, tool_name="clarify", args={"q": "x"}, session_id="child-1")
    now["t"] = 30.0
    step(dispatcher.on_post_llm_call, session_id="child-2", platform=PLATFORM_SUBAGENT)
    step(hermes_push._on_session_end,
         session_id="child-2", completed=True, interrupted=False, platform=PLATFORM_SUBAGENT)
    step(dispatcher.on_post_llm_call, session_id="child-1", platform=PLATFORM_SUBAGENT)
    step(hermes_push._on_session_end,
         session_id="child-1", completed=False, interrupted=False, platform=PLATFORM_SUBAGENT)

    # After all of that the parent is still the correlation target.
    assert current_turn_session() == "parent"


# ---------------------------------------------------------------------------
# Thread boundary: hermes-agent runs delegated children on worker threads
# ---------------------------------------------------------------------------
#
# ``tools/delegate_tool.py`` submits every child's ``run_conversation`` to a
# ``DaemonThreadPoolExecutor`` — the batch path one per child, and even the
# "single task, run directly" path to a one-worker executor so it can enforce
# the child timeout. Neither copies the parent's context. So every hook a child
# fires runs on a DIFFERENT thread from the parent's, and the in-thread tests
# above model only a host that runs a fork inline.
#
# The registry is process-global (works across the boundary); the turn tracker
# is per-thread (cannot be corrupted across it — and cannot be READ across it
# either, which is why an approval raised inside a child does not carry the
# parent's id).


def _run_child_lifecycle_in_thread(dispatcher, session_id: str, *, fail: bool = False):
    """Drive a full child turn on its own thread; return what it observed."""
    observed = {}

    def body():
        observed["tracker_at_entry"] = current_turn_session()
        hermes_push._on_pre_llm_call(session_id=session_id, platform=PLATFORM_SUBAGENT)
        dispatcher.on_pre_tool_call(
            tool_name="shell", args={"command": "x"}, session_id=session_id
        )
        # An approval raised INSIDE the child, on the child's own thread.
        observed["approval"] = map_approval(surface="gateway", session_key=f"{session_id}-key")
        dispatcher.on_post_llm_call(session_id=session_id, platform=PLATFORM_SUBAGENT)
        hermes_push._on_session_end(
            session_id=session_id,
            completed=not fail,
            interrupted=False,
            platform=PLATFORM_SUBAGENT,
        )
        observed["tracker_at_exit"] = current_turn_session()

    t = threading.Thread(target=body)
    t.start()
    t.join(timeout=5)
    assert not t.is_alive()
    return observed


def test_child_lifecycle_on_a_worker_thread_leaves_the_parent_intact(monkeypatch, tmp_path):
    """The real production shape: the whole child runs off-thread."""
    dispatcher, sink, policy, now = _wire_clarify_suppression(monkeypatch, tmp_path)

    hermes_push._on_pre_llm_call(session_id="parent")
    dispatcher.on_pre_tool_call(tool_name="delegate_task", args={}, session_id="parent")

    _run_child_lifecycle_in_thread(dispatcher, "child-1")

    assert sink.sent == []  # not one child push
    assert is_internal_session("child-1") is False  # registry pruned across threads
    assert current_turn_session() == "parent"  # parent's tracker untouched
    assert "parent" in policy._turn_starts  # and so is its duration anchor
    assert "child-1" not in policy._turn_starts

    # The parent's own turn then completes normally — exactly one push.
    now["t"] = 45.0
    dispatcher.on_post_llm_call(session_id="parent", platform="gateway")
    assert _types(sink) == ["complete"]
    assert _sids(sink) == ["parent"]


def test_approval_inside_a_child_thread_does_not_carry_the_parent_id(monkeypatch, tmp_path):
    """Pins the LIMIT of the approval correlation — do not document otherwise.

    The turn tracker is a ContextVar + ``threading.local``; a worker thread
    starts with a fresh context and its own thread-local, so an approval raised
    inside a delegated child reads an EMPTY tracker and falls through
    ``_approval_session_id`` to the ``session_key`` fallback. It does NOT resolve
    to the parent chat. (In production such an approval is normally answered by
    the non-interactive callback installed into the worker thread and fires with
    ``surface="cli"``, which ``map_approval`` skips outright.)
    """
    dispatcher, sink, _policy, _now = _wire_clarify_suppression(monkeypatch, tmp_path)
    hermes_push._on_pre_llm_call(session_id="parent")

    observed = _run_child_lifecycle_in_thread(dispatcher, "child-1")

    assert observed["tracker_at_entry"] == ""  # the parent's id is NOT visible here
    assert observed["approval"] is not None
    assert observed["approval"]["session_id"] == "child-1-key"  # NOT "parent"

    # …while an approval raised on the PARENT's thread still correlates.
    dispatcher.on_pre_approval_request(surface="gateway", session_key="Kx", command="rm")
    assert current_turn_session() == "parent"
    assert _sids(sink) == ["parent"]


def test_concurrent_children_emit_exactly_one_parent_complete(monkeypatch, tmp_path):
    """Batch delegation: N children in parallel, all through the shared registry.

    The registry is lock-guarded because production fans out up to
    ``delegation.max_children`` concurrent children; this is the test that
    actually exercises that concurrency.
    """
    dispatcher, sink, policy, now = _wire_clarify_suppression(monkeypatch, tmp_path)
    hermes_push._on_pre_llm_call(session_id="parent")

    threads = [
        threading.Thread(
            target=_run_child_lifecycle_in_thread,
            args=(dispatcher, f"child-{i}"),
            kwargs={"fail": i % 2 == 0},  # half of them fail — still no error push
        )
        for i in range(8)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)
    assert not any(t.is_alive() for t in threads)

    assert sink.sent == []
    assert all(not is_internal_session(f"child-{i}") for i in range(8))
    assert current_turn_session() == "parent"
    assert "parent" in policy._turn_starts

    now["t"] = 60.0
    dispatcher.on_post_llm_call(session_id="parent", platform="gateway")
    assert _types(sink) == ["complete"]
    assert _sids(sink) == ["parent"]


def test_reused_pool_worker_may_hold_a_stale_sibling_id_never_the_parent(
    monkeypatch, tmp_path
):
    """Two children on ONE worker thread — a shape today's agent does NOT produce.

    Be honest about what this is: ``tools/delegate_tool.py``'s
    ``_run_single_child`` builds a FRESH one-worker ``DaemonThreadPoolExecutor``
    per child and submits exactly one ``run_conversation`` into it, so the hooks
    always fire on a thread no other child has touched. The batch path's outer
    pool does reuse workers, but those workers run ``_run_single_child`` — never
    a hook. Worker reuse at the hook level therefore does not happen upstream
    today; this test MODELS it deliberately, because the plugin does not control
    the agent's threading and the docs state the weaker guarantee accordingly.

    What it pins is the exact strength of that guarantee: even when a worker IS
    recycled, an approval raised inside a child reads an empty tracker **or a
    stale sibling's id** — but NEVER the parent's. Both are forks the app has no
    list row for, so the user-visible outcome is unchanged; "never the parent's"
    is the load-bearing half.

    The children here take the COLD-registry path (tool call before their own
    ``pre_llm_call``) because that is the only path that ever writes the tracker
    on a worker thread at all — without it there would be nothing to go stale and
    the test would be vacuous.
    """
    dispatcher, sink, policy, now = _wire_clarify_suppression(monkeypatch, tmp_path)

    hermes_push._on_pre_llm_call(session_id="parent")
    dispatcher.on_pre_tool_call(tool_name="delegate_task", args={}, session_id="parent")

    lock = threading.Lock()
    observed: List[tuple] = []

    def child(sid: str) -> None:
        # Whatever this worker carried in from a previous work item.
        entry_tracker = current_turn_session()
        entry_approval = map_approval(surface="gateway", session_key=f"{sid}-key")
        # Cold registry: this child's tool call beats its own pre_llm_call.
        dispatcher.on_pre_tool_call(
            tool_name="shell", args={"command": "x"}, session_id=sid
        )
        hermes_push._on_pre_llm_call(session_id=sid, platform=PLATFORM_SUBAGENT)
        dispatcher.on_post_llm_call(session_id=sid, platform=PLATFORM_SUBAGENT)
        hermes_push._on_session_end(
            session_id=sid, completed=True, interrupted=False, platform=PLATFORM_SUBAGENT
        )
        with lock:
            observed.append((sid, entry_tracker, entry_approval))

    children = [f"child-{i}" for i in range(4)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(child, children))

    assert len(observed) == 4
    # 4 work items over at most 2 workers ⇒ at least 2 of them ran on a thread
    # that had already run a child. If this ever goes empty the test has stopped
    # modelling reuse and the claim below is unpinned.
    carried_over = [(sid, tracker) for sid, tracker, _ in observed if tracker]
    assert carried_over, "no pool worker was reused — this test is now vacuous"

    for sid, tracker, approval in observed:
        assert tracker != "parent"  # THE invariant
        assert tracker in ("", *children)
        assert tracker != sid  # a worker never runs the same child twice
        assert approval is not None
        if tracker:
            # A stale SIBLING's id wins over the session_key fallback…
            assert approval["session_id"] == tracker
        else:
            assert approval["session_id"] == f"{sid}-key"
        assert approval["session_id"] != "parent"  # …but never the parent's

    # None of that reached the sink, the registry drained, and the parent is
    # untouched on its own thread.
    assert sink.sent == []
    assert all(not is_internal_session(c) for c in children)
    assert current_turn_session() == "parent"
    assert "parent" in policy._turn_starts

    now["t"] = 60.0
    dispatcher.on_post_llm_call(session_id="parent", platform="gateway")
    assert _types(sink) == ["complete"]
    assert _sids(sink) == ["parent"]


def test_curator_fork_emits_nothing_end_to_end(monkeypatch, tmp_path):
    """``agent/curator.py`` forks with ``platform=PLATFORM_CURATOR`` and its own id.

    Same shape as a subagent, but its session has no list row in the app at all,
    so a "Turn complete" for it would strand a tapping user in a spurious empty
    chat. Filtered by the same deny-list; the parent is unaffected.
    """
    dispatcher, sink, policy, now = _wire_clarify_suppression(monkeypatch, tmp_path)

    hermes_push._on_pre_llm_call(session_id="parent")
    hermes_push._on_pre_llm_call(session_id="curator-1", platform=PLATFORM_CURATOR)
    assert is_internal_session("curator-1") is True
    assert "curator-1" not in policy._turn_starts

    now["t"] = 30.0
    dispatcher.on_post_llm_call(session_id="curator-1", platform=PLATFORM_CURATOR)
    hermes_push._on_session_end(
        session_id="curator-1", completed=False, interrupted=False, platform=PLATFORM_CURATOR
    )
    assert sink.sent == []
    assert is_internal_session("curator-1") is False
    assert current_turn_session() == "parent"

    now["t"] = 45.0
    dispatcher.on_post_llm_call(session_id="parent", platform="gateway")
    assert _types(sink) == ["complete"]
    assert _sids(sink) == ["parent"]


def test_registry_is_warm_before_the_childs_first_tool_call(monkeypatch, tmp_path):
    """The real hook ORDER is what makes the platform-less pre_tool_call safe.

    ``pre_llm_call`` (which carries ``platform``) always precedes the child's
    first ``pre_tool_call`` (which does not), so the registry identifies the
    child in time. Driven end to end here rather than pre-seeded, so a change to
    that ordering assumption is visible. The cold case — a tool call arriving
    first — is pinned in ``test_triggers.py``.
    """
    dispatcher, sink, _policy, _now = _wire_clarify_suppression(monkeypatch, tmp_path)

    hermes_push._on_pre_llm_call(session_id="parent")
    hermes_push._on_pre_llm_call(session_id="child-1", platform=PLATFORM_SUBAGENT)
    assert is_internal_session("child-1") is True  # warm before any tool call

    dispatcher.on_pre_tool_call(tool_name="clarify", args={"q": "x"}, session_id="child-1")
    assert sink.sent == []
    assert current_turn_session() == "parent"


# ---------------------------------------------------------------------------
# Deny-list widening precondition (the trap behind the background_review ask)
# ---------------------------------------------------------------------------


def test_a_fork_sharing_the_parent_session_id_would_suppress_the_parent(monkeypatch, tmp_path):
    """Executable form of the ``INTERNAL_PLATFORMS`` precondition.

    A platform may join the deny-list ONLY if that fork carries its OWN
    ``session_id``. ``agent/background_review.py`` does not — it pins
    ``review_agent.session_id = agent.session_id`` — so the obvious-looking
    upstream ask ("give the review fork a distinct ``platform``") is a TRAP:
    the fork's ``pre_llm_call`` would file the PARENT's id in the registry and
    every pushing mapper would then drop the user's own turn events for the
    whole review run (~30s-2min), or until the entry is pruned/evicted if that
    fork's ``on_session_end`` never fires (best-effort upstream). One spurious
    extra push would become no pushes at all.

    This test does NOT assert desired behaviour, and it is NOT the tripwire: it
    characterises the consequence by monkeypatching the union in, so it would
    still PASS if ``"review"`` really joined :data:`triggers.INTERNAL_PLATFORMS`
    (the union would simply be a no-op). The assertion that actually goes red on
    any widening is ``test_internal_platforms_is_the_single_deny_list``, whose
    failure message points back at this precondition.
    """
    dispatcher, _sink, _policy, _now = _wire_clarify_suppression(monkeypatch, tmp_path)
    parent = "parent-session"

    # Baseline: the user's own turn pushes.
    assert triggers.map_complete(session_id=parent, platform="gateway") is not None

    # The hypothetical upstream "fix": a distinct platform for the review fork,
    # added to the deny-list — but the fork still reports the PARENT's id.
    monkeypatch.setattr(
        triggers,
        "INTERNAL_PLATFORMS",
        frozenset(triggers.INTERNAL_PLATFORMS | {"review"}),
    )
    hermes_push._on_pre_llm_call(session_id=parent, platform="review")

    assert triggers.is_internal_session(parent) is True  # the PARENT is now "a fork"
    assert triggers.map_complete(session_id=parent, platform="gateway") is None
    assert (
        triggers.map_session_end(
            session_id=parent, platform="gateway", completed=False, interrupted=False
        )
        is None
    )

    # Bounded only by the fork's own end firing, or by FIFO eviction — after the
    # prune the parent pushes again.
    dispatcher.on_session_end(
        session_id=parent, platform="review", completed=True, interrupted=False
    )
    assert triggers.is_internal_session(parent) is False
    assert triggers.map_complete(session_id=parent, platform="gateway") is not None
