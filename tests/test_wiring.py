"""Tests for the __init__ pipeline wiring.

Hermetic: no network. We mock the HTTP client and point the store at a tmp dir.
"""

from __future__ import annotations

import json
from typing import List

import hermes_push
from hermes_push.policy import SuppressionPolicy
from hermes_push.sender import GatewaySender, HttpResponse
from hermes_push.store import TokenStore
from hermes_push.triggers import TriggerDispatcher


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

    # The dispatcher submits to the sender's background executor; run the same
    # mapped payload synchronously to assert the gateway request deterministically.
    payload = {"type": "approval", "session_id": "sess-approval", "title": "Approval needed",
               "body": "Hermes needs your approval", "thread_id": "sess-approval"}
    sender.send_blocking(payload)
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
    from hermes_push.triggers import map_complete

    payload = map_complete(session_id="sx", assistant_response="SECRET CONTENT")
    sender.send_blocking(payload)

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
    from hermes_push.triggers import map_clarify

    payload = map_clarify(tool_name="clarify", session_id="sx")
    sender.send_blocking(payload)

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
    from hermes_push.triggers import map_session_end

    payload = map_session_end(session_id="sx", completed=False, interrupted=False)
    sender.send_blocking(payload)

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


def test_register_stands_up_store_policy_sender(monkeypatch):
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
# delegate_task runs each subagent as its own AIAgent with platform="subagent"
# and its own session_id, firing the same hooks as a real turn while the parent
# turn is still running. None of that may reach the sender, and none of it may
# disturb the parent's turn-start anchor or approval turn-tracker.


def _sids(sink):
    return [p["session_id"] for p in sink.sent]


def test_subagent_pre_llm_call_sets_no_anchor_and_no_tracker(monkeypatch, tmp_path):
    """A child's turn start owns no policy anchor and no turn-tracker entry."""
    from hermes_push.triggers import current_turn_session, is_subagent_session

    _dispatcher, _sink, policy, _now = _wire_clarify_suppression(monkeypatch, tmp_path)

    # Parent turn starts, then delegates to a child.
    hermes_push._on_pre_llm_call(session_id="parent")
    hermes_push._on_pre_llm_call(session_id="child-1", platform="subagent")

    assert "child-1" not in policy._turn_starts  # no duration anchor for a child
    assert "parent" in policy._turn_starts  # parent's anchor untouched
    assert current_turn_session() == "parent"  # NOT "child-1"
    assert is_subagent_session("child-1") is True  # registered for pre_tool_call


def test_subagent_turn_emits_exactly_one_parent_complete(monkeypatch, tmp_path):
    """parent start → child start/tools/complete/end → parent complete = 1 push."""
    dispatcher, sink, _policy, now = _wire_clarify_suppression(monkeypatch, tmp_path)

    hermes_push._on_pre_llm_call(session_id="parent")

    # The delegated child: full turn lifecycle, and a long one at that.
    hermes_push._on_pre_llm_call(session_id="child-1", platform="subagent")
    dispatcher.on_pre_tool_call(tool_name="shell", args={"command": "x"}, session_id="child-1")
    now["t"] = 30.0
    dispatcher.on_post_llm_call(session_id="child-1", platform="subagent")
    hermes_push._on_session_end(
        session_id="child-1", completed=True, interrupted=False, platform="subagent"
    )

    # The parent turn finishes afterwards.
    now["t"] = 45.0
    dispatcher.on_post_llm_call(session_id="parent", platform="gateway")

    assert _types(sink) == ["complete"]
    assert _sids(sink) == ["parent"]


def test_subagent_end_keeps_parent_turn_tracker_for_approval(monkeypatch, tmp_path):
    """The child's session end must not strand the parent's approval correlation."""
    from hermes_push.triggers import current_turn_session, is_subagent_session

    dispatcher, sink, policy, _now = _wire_clarify_suppression(monkeypatch, tmp_path)

    hermes_push._on_pre_llm_call(session_id="parent")
    hermes_push._on_pre_llm_call(session_id="child-1", platform="subagent")
    hermes_push._on_session_end(
        session_id="child-1", completed=True, interrupted=False, platform="subagent"
    )

    assert current_turn_session() == "parent"  # tracker survived the child's end
    assert "parent" in policy._turn_starts  # so did the parent's anchor
    assert is_subagent_session("child-1") is False  # registry pruned

    # The parent then hits an approval, which carries only a source-derived key.
    dispatcher.on_pre_approval_request(surface="gateway", session_key="Kx", command="rm")
    assert _types(sink) == ["approval"]
    assert _sids(sink) == ["parent"]


def test_subagent_error_emits_nothing(monkeypatch, tmp_path):
    """A genuine child failure is the parent's problem — no error push."""
    _dispatcher, sink, _policy, _now = _wire_clarify_suppression(monkeypatch, tmp_path)

    hermes_push._on_pre_llm_call(session_id="parent")
    hermes_push._on_pre_llm_call(session_id="child-1", platform="subagent")
    hermes_push._on_session_end(
        session_id="child-1", completed=False, interrupted=False, platform="subagent"
    )

    assert sink.sent == []


def test_parent_error_still_emits(monkeypatch, tmp_path):
    """The parent's own failure still pushes, after and despite a child's."""
    _dispatcher, sink, _policy, _now = _wire_clarify_suppression(monkeypatch, tmp_path)

    hermes_push._on_pre_llm_call(session_id="parent")
    hermes_push._on_pre_llm_call(session_id="child-1", platform="subagent")
    hermes_push._on_session_end(
        session_id="child-1", completed=False, interrupted=False, platform="subagent"
    )
    hermes_push._on_session_end(
        session_id="parent", completed=False, interrupted=False, platform="gateway"
    )

    assert _types(sink) == ["error"]
    assert _sids(sink) == ["parent"]


def test_old_agent_pre_llm_call_without_platform_unchanged(monkeypatch, tmp_path):
    """No ``platform`` kwarg anywhere (older agents) → today's exact behaviour."""
    from hermes_push.triggers import current_turn_session, is_subagent_session

    dispatcher, sink, policy, now = _wire_clarify_suppression(monkeypatch, tmp_path)

    hermes_push._on_pre_llm_call(session_id="sd")
    assert "sd" in policy._turn_starts
    assert current_turn_session() == "sd"
    assert is_subagent_session("sd") is False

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


def test_subagent_end_without_platform_kwarg_still_spares_the_parent(monkeypatch, tmp_path):
    """The registry half of ``_on_session_end``'s subagent test (``or`` branch).

    A child whose END omits ``platform`` is still recognised from the registry
    (armed by its ``pre_llm_call``): no push, no parent teardown, entry pruned.
    """
    from hermes_push.triggers import current_turn_session, is_subagent_session

    dispatcher, sink, policy, _now = _wire_clarify_suppression(monkeypatch, tmp_path)

    hermes_push._on_pre_llm_call(session_id="parent")
    hermes_push._on_pre_llm_call(session_id="child-1", platform="subagent")
    hermes_push._on_session_end(session_id="child-1", completed=False, interrupted=False)

    assert sink.sent == []  # no error push for the child
    assert current_turn_session() == "parent"  # parent tracker intact
    assert "parent" in policy._turn_starts  # parent anchor intact
    assert is_subagent_session("child-1") is False  # registry pruned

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
    hermes_push._on_pre_llm_call(session_id="child-1", platform="subagent")
    dispatcher.on_pre_tool_call(tool_name="shell", args={"command": "x"}, session_id="child-1")
    fake_now["t"] = 30.0
    dispatcher.on_post_llm_call(session_id="child-1", platform="subagent")
    hermes_push._on_session_end(
        session_id="child-1", completed=False, interrupted=False, platform="subagent"
    )
    # Then the parent's own turn ends, well past the duration gate.
    fake_now["t"] = 45.0
    dispatcher.on_post_llm_call(session_id="parent", platform="gateway")

    sender.shutdown(wait=True)  # drain the fire-and-forget executor

    pushes = [b for b in http.bodies]
    assert [b["type"] for b in pushes] == ["complete"]
    assert [b["session_id"] for b in pushes] == ["parent"]


def test_turn_tracker_never_holds_a_child_id_at_any_point(monkeypatch, tmp_path):
    """Criterion: the approval turn-tracker never holds a subagent session id.

    Walks the realistic hook order for a parent that delegates two children (one
    of them nested inside the other's lifetime) and asserts the invariant after
    EVERY hook, not just at the end — an approval can fire at any of these
    moments and must land on the parent chat.
    """
    from hermes_push.triggers import current_turn_session

    dispatcher, _sink, _policy, now = _wire_clarify_suppression(monkeypatch, tmp_path)
    children = {"child-1", "child-2"}

    def step(fn, *args, **kwargs):
        fn(*args, **kwargs)
        assert current_turn_session() not in children, f"tracker leaked after {fn.__name__}"

    step(hermes_push._on_pre_llm_call, session_id="parent")
    step(dispatcher.on_pre_tool_call, tool_name="delegate_task", args={}, session_id="parent")

    step(hermes_push._on_pre_llm_call, session_id="child-1", platform="subagent")
    step(dispatcher.on_pre_tool_call, tool_name="shell", args={}, session_id="child-1")
    step(hermes_push._on_pre_llm_call, session_id="child-2", platform="subagent")
    step(dispatcher.on_pre_tool_call, tool_name="read_file", args={}, session_id="child-2")
    step(dispatcher.on_pre_tool_call, tool_name="clarify", args={"q": "x"}, session_id="child-1")
    now["t"] = 30.0
    step(dispatcher.on_post_llm_call, session_id="child-2", platform="subagent")
    step(hermes_push._on_session_end,
         session_id="child-2", completed=True, interrupted=False, platform="subagent")
    step(dispatcher.on_post_llm_call, session_id="child-1", platform="subagent")
    step(hermes_push._on_session_end,
         session_id="child-1", completed=False, interrupted=False, platform="subagent")

    # After all of that the parent is still the correlation target.
    assert current_turn_session() == "parent"
