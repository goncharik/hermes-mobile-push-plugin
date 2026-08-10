"""Tests for the trigger → generic-payload mapping layer.

Covers the payload types (approval, clarify, complete, error), the approval
``surface`` gating (gateway → mapped, cli → skipped), the ``post_llm_call`` →
complete and ``on_session_end`` → error hook mappers, and the privacy rule: no
message content / args / reasoning / command / assistant response may leak into a
payload.
"""

from __future__ import annotations

from typing import Any, Dict, List

import pytest

from hermes_push import triggers
from hermes_push.triggers import (
    BODIES,
    PLATFORM_SUBAGENT,
    TITLES,
    TYPE_APPROVAL,
    TYPE_CLARIFY,
    TYPE_COMPLETE,
    TYPE_ERROR,
    TriggerDispatcher,
    clear_subagent_sessions,
    clear_turn_session,
    current_turn_session,
    discard_subagent_session,
    is_subagent_platform,
    is_subagent_session,
    make_payload,
    map_approval,
    map_clarify,
    map_complete,
    map_session_end,
    record_subagent_session,
    record_turn_session,
)


# Sentinels that must NEVER appear anywhere in a produced payload. They stand in
# for the kind of sensitive content the host passes alongside each event.
_SECRET_STRINGS = (
    "rm -rf /home/user/secret",   # approval command
    "delete the production db",   # approval description
    "What is your AWS key?",      # user_message
    "Traceback: secret stack",    # error / failure detail
    "Here is the answer: 42 …",   # assistant_response text
    "<reasoning> chain </reasoning>",
)


def _assert_generic_payload(payload: Dict[str, str], *, ptype: str, sid: str) -> None:
    """Assert a payload is the exact generic shape and leaks no content."""
    assert payload == {
        "type": ptype,
        "session_id": sid,
        "title": TITLES[ptype],
        "body": BODIES[ptype],
        "thread_id": sid,
    }
    # Privacy: the only dynamic value is the (caller-supplied) session id.
    blob = "".join(str(v) for v in payload.values())
    for secret in _SECRET_STRINGS:
        assert secret not in blob, f"content leaked into payload: {secret!r}"


# ---------------------------------------------------------------------------
# make_payload
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "ptype", [TYPE_APPROVAL, TYPE_CLARIFY, TYPE_COMPLETE, TYPE_ERROR]
)
def test_make_payload_is_generic_for_every_type(ptype: str) -> None:
    payload = make_payload(ptype, "sess-123")
    _assert_generic_payload(payload, ptype=ptype, sid="sess-123")
    # thread_id collapses on the session.
    assert payload["thread_id"] == payload["session_id"]


def test_make_payload_rejects_unknown_type() -> None:
    with pytest.raises(ValueError):
        make_payload("bogus", "s1")


def test_distinct_titles_and_bodies_per_type() -> None:
    # The four types must be distinguishable by copy alone.
    assert len(set(TITLES.values())) == 4
    assert len(set(BODIES.values())) == 4


# ---------------------------------------------------------------------------
# approval: pre_approval_request hook mapping + surface gating
# ---------------------------------------------------------------------------


def test_approval_gateway_surface_maps_to_payload() -> None:
    payload = map_approval(
        command="rm -rf /home/user/secret",
        description="delete the production db",
        pattern_key="rm",
        pattern_keys=["rm"],
        session_key="sess-approval",
        surface="gateway",
    )
    assert payload is not None
    _assert_generic_payload(payload, ptype=TYPE_APPROVAL, sid="sess-approval")


def test_approval_cli_surface_is_skipped() -> None:
    payload = map_approval(
        command="rm -rf /home/user/secret",
        session_key="sess-approval",
        surface="cli",
    )
    assert payload is None


def test_approval_missing_surface_is_skipped() -> None:
    # No/unknown surface → don't push (fail safe; never spam on CLI-only).
    assert map_approval(session_key="s1") is None
    assert map_approval(session_key="s1", surface="") is None


def test_approval_session_id_falls_back_to_session_id_kwarg() -> None:
    payload = map_approval(surface="gateway", session_id="from-sid")
    assert payload is not None
    assert payload["session_id"] == "from-sid"


def test_approval_empty_session_id_is_skipped() -> None:
    # An empty session id would make the gateway reject (400) → silent drop. Skip instead.
    assert map_approval(surface="gateway") is None
    assert map_approval(surface="gateway", session_key="") is None
    assert map_approval(surface="gateway", session_id="") is None


# ---------------------------------------------------------------------------
# complete: post_llm_call hook mapping (reads only session_id, never content)
# ---------------------------------------------------------------------------


def test_post_llm_call_maps_to_complete() -> None:
    # post_llm_call fires with user_message / assistant_response / history; NONE
    # of it may leak into the generic payload.
    payload = map_complete(
        session_id="sess-c",
        task_id="t1",
        turn_id="turn-1",
        user_message="What is your AWS key?",
        assistant_response="Here is the answer: 42 …",
        conversation_history=[{"role": "assistant", "reasoning": "<reasoning> chain </reasoning>"}],
        model="gpt-4",
        platform="gateway",
    )
    assert payload is not None
    _assert_generic_payload(payload, ptype=TYPE_COMPLETE, sid="sess-c")


def test_post_llm_call_session_key_fallback() -> None:
    payload = map_complete(session_key="sk")
    assert payload is not None
    assert payload["session_id"] == "sk"


def test_post_llm_call_empty_session_id_is_skipped() -> None:
    assert map_complete() is None
    assert map_complete(session_id="") is None


# ---------------------------------------------------------------------------
# clarify: pre_tool_call hook mapping (filtered to the clarify tool)
# ---------------------------------------------------------------------------


def test_pre_tool_call_clarify_maps_to_clarify() -> None:
    # The clarify tool's args carry the question/choices — NONE may leak.
    payload = map_clarify(
        tool_name="clarify",
        args={
            "question": "What is your AWS key?",
            "choices": ["delete the production db", "Traceback: secret stack"],
        },
        session_id="sess-clarify",
        task_id="t1",
        turn_id="turn-1",
        tool_call_id="tc-1",
    )
    assert payload is not None
    _assert_generic_payload(payload, ptype=TYPE_CLARIFY, sid="sess-clarify")


def test_pre_tool_call_non_clarify_tool_is_skipped() -> None:
    # pre_tool_call fires for EVERY tool; only clarify should produce a push.
    assert map_clarify(tool_name="shell", args={"command": "rm -rf /home/user/secret"},
                       session_id="s1") is None
    assert map_clarify(tool_name="", session_id="s1") is None
    assert map_clarify(session_id="s1") is None  # no tool_name at all


def test_pre_tool_call_clarify_session_key_fallback() -> None:
    payload = map_clarify(tool_name="clarify", session_key="sk")
    assert payload is not None
    assert payload["session_id"] == "sk"


def test_pre_tool_call_clarify_empty_session_id_is_skipped() -> None:
    assert map_clarify(tool_name="clarify") is None
    assert map_clarify(tool_name="clarify", session_id="") is None


# ---------------------------------------------------------------------------
# error: on_session_end hook mapping (only genuine failures push)
# ---------------------------------------------------------------------------


def test_session_end_failure_maps_to_error() -> None:
    payload = map_session_end(
        session_id="sess-e",
        completed=False,
        interrupted=False,
        model="gpt-4",
        platform="gateway",
    )
    assert payload is not None
    _assert_generic_payload(payload, ptype=TYPE_ERROR, sid="sess-e")


def test_session_end_success_produces_no_error() -> None:
    # Success is already covered by post_llm_call's complete push.
    assert map_session_end(session_id="s", completed=True, interrupted=False) is None


def test_session_end_interrupted_produces_no_error() -> None:
    # User-initiated stop — never notify, even if not "completed".
    assert map_session_end(session_id="s", completed=False, interrupted=True) is None
    assert map_session_end(session_id="s", completed=True, interrupted=True) is None


def test_session_end_failure_empty_session_id_is_skipped() -> None:
    assert map_session_end(completed=False, interrupted=False) is None
    assert map_session_end(session_id="", completed=False, interrupted=False) is None


# ---------------------------------------------------------------------------
# TriggerDispatcher: sink wiring + non-raising behaviour
# ---------------------------------------------------------------------------


def test_dispatcher_feeds_approval_payload_to_sink() -> None:
    collected: List[Dict[str, str]] = []
    d = TriggerDispatcher(sink=collected.append)

    result = d.on_pre_approval_request(surface="gateway", session_key="s1", command="x")
    assert result is None  # observer hook never alters flow
    assert len(collected) == 1
    _assert_generic_payload(collected[0], ptype=TYPE_APPROVAL, sid="s1")


def test_dispatcher_skips_cli_approval_no_sink_call() -> None:
    collected: List[Dict[str, str]] = []
    d = TriggerDispatcher(sink=collected.append)

    d.on_pre_approval_request(surface="cli", session_key="s1")
    assert collected == []


def test_dispatcher_feeds_complete_payload_to_sink() -> None:
    collected: List[Dict[str, str]] = []
    d = TriggerDispatcher(sink=collected.append)

    result = d.on_post_llm_call(
        session_id="s1",
        user_message="What is your AWS key?",
        assistant_response="Here is the answer: 42 …",
    )
    assert result is None
    assert len(collected) == 1
    _assert_generic_payload(collected[0], ptype=TYPE_COMPLETE, sid="s1")


def test_dispatcher_feeds_clarify_payload_to_sink() -> None:
    collected: List[Dict[str, str]] = []
    d = TriggerDispatcher(sink=collected.append)

    result = d.on_pre_tool_call(
        tool_name="clarify",
        args={"question": "What is your AWS key?"},
        session_id="s1",
    )
    assert result is None  # observer hook never blocks the tool
    assert len(collected) == 1
    _assert_generic_payload(collected[0], ptype=TYPE_CLARIFY, sid="s1")


def test_dispatcher_skips_non_clarify_tool_no_sink_call() -> None:
    collected: List[Dict[str, str]] = []
    d = TriggerDispatcher(sink=collected.append)

    assert d.on_pre_tool_call(tool_name="shell", args={"command": "x"}, session_id="s1") is None
    assert collected == []


def test_dispatcher_feeds_error_only_on_failure() -> None:
    collected: List[Dict[str, str]] = []
    d = TriggerDispatcher(sink=collected.append)

    assert d.on_session_end(session_id="ok", completed=True, interrupted=False) is None
    assert d.on_session_end(session_id="int", completed=False, interrupted=True) is None
    assert d.on_session_end(session_id="fail", completed=False, interrupted=False) is None

    assert [p["type"] for p in collected] == [TYPE_ERROR]
    assert collected[0]["session_id"] == "fail"


def test_dispatcher_default_sink_is_noop_safe() -> None:
    # No sink injected → drops payloads without raising.
    d = TriggerDispatcher()
    d.on_pre_approval_request(surface="gateway", session_key="s1")
    d.on_pre_tool_call(tool_name="clarify", session_id="s1")  # must not raise
    d.on_post_llm_call(session_id="s1")  # must not raise
    d.on_session_end(session_id="s1", completed=False, interrupted=False)


def test_dispatcher_swallows_sink_errors() -> None:
    def boom(_payload: Dict[str, str]) -> None:
        raise RuntimeError("sink exploded")

    d = TriggerDispatcher(sink=boom)
    # A failing sink must never propagate into the host hook thread.
    assert d.on_pre_approval_request(surface="gateway", session_key="s1") is None
    assert d.on_pre_tool_call(tool_name="clarify", session_id="s1") is None
    assert d.on_post_llm_call(session_id="s1") is None
    assert d.on_session_end(session_id="s1", completed=False, interrupted=False) is None


def test_set_sink_replaces_sink() -> None:
    first: List[Dict[str, str]] = []
    second: List[Dict[str, str]] = []
    d = TriggerDispatcher(sink=first.append)
    d.set_sink(second.append)

    d.on_pre_approval_request(surface="gateway", session_key="s1")
    assert first == []
    assert len(second) == 1


# ---------------------------------------------------------------------------
# current-turn tracker → approval session-id correlation
# ---------------------------------------------------------------------------
#
# The bug: pre_approval_request carries only a source-derived session_key that
# diverges from agent.session_id (the id the app opens chats by). The plugin sees
# the real session_id earlier in the same turn (pre_llm_call / pre_tool_call), so
# the approval must correlate to that recorded id — matching complete.


def test_record_and_read_turn_session_roundtrip() -> None:
    assert current_turn_session() == ""
    record_turn_session("S-live")
    assert current_turn_session() == "S-live"
    clear_turn_session()
    assert current_turn_session() == ""


def test_record_turn_session_ignores_empty() -> None:
    record_turn_session("S1")
    record_turn_session("")  # must not wipe a good value
    assert current_turn_session() == "S1"


def test_approval_uses_pre_llm_call_turn_session_over_session_key() -> None:
    # pre_llm_call(session_id="S1"), then approval with a diverging session_key.
    record_turn_session("S1")
    payload = map_approval(surface="gateway", session_key="Kx")
    assert payload is not None
    assert payload["session_id"] == "S1"  # NOT "Kx"
    _assert_generic_payload(payload, ptype=TYPE_APPROVAL, sid="S1")


def test_approval_uses_pre_tool_call_turn_session_over_session_key() -> None:
    # pre_tool_call(tool_name="something", session_id="S2") records the turn id.
    d = TriggerDispatcher()
    d.on_pre_tool_call(tool_name="something", args={"x": 1}, session_id="S2")
    payload = map_approval(surface="gateway", session_key="Ky")
    assert payload is not None
    assert payload["session_id"] == "S2"


def test_approval_falls_back_to_session_key_without_turn_signal() -> None:
    # No prior turn signal, only session_key → last-resort fallback, no regression.
    assert current_turn_session() == ""
    payload = map_approval(surface="gateway", session_key="Kz")
    assert payload is not None
    assert payload["session_id"] == "Kz"


def test_approval_prefers_explicit_session_id_over_session_key() -> None:
    # No turn signal, but an explicit session_id kwarg beats session_key.
    payload = map_approval(surface="gateway", session_id="Sid", session_key="Key")
    assert payload is not None
    assert payload["session_id"] == "Sid"


def test_approval_still_skipped_for_cli_even_with_turn_session() -> None:
    record_turn_session("S1")
    assert map_approval(surface="cli", session_key="Kx") is None


def test_approval_skipped_when_resolved_id_empty() -> None:
    # No turn signal, no ids → nothing to push.
    assert current_turn_session() == ""
    assert map_approval(surface="gateway") is None


def test_turn_tracker_does_not_leak_into_complete_or_clarify() -> None:
    # complete / clarify keep using their own session_id, never the tracker.
    record_turn_session("TRACKED")
    complete = map_complete(session_id="C1")
    assert complete is not None and complete["session_id"] == "C1"
    clarify = map_clarify(tool_name="clarify", session_id="CL1")
    assert clarify is not None and clarify["session_id"] == "CL1"


# ---------------------------------------------------------------------------
# subagent filtering (hermes-mobile #64)
# ---------------------------------------------------------------------------
#
# delegate_task runs each subagent as its own AIAgent with platform="subagent"
# and its own session_id, firing the same hooks as a real turn. Those must NOT
# produce complete/error pushes (the parent turn is still running), and a
# subagent's pre_tool_call (which carries no platform) must not hijack the
# approval turn-tracker.


def test_is_subagent_platform_matches_only_exact_value() -> None:
    assert is_subagent_platform(platform=PLATFORM_SUBAGENT) is True
    assert is_subagent_platform(platform="gateway") is False
    assert is_subagent_platform(platform="cli") is False
    assert is_subagent_platform(platform="") is False
    assert is_subagent_platform(platform=None) is False
    assert is_subagent_platform() is False  # old agents pass no platform at all
    assert is_subagent_platform(platform="SUBAGENT") is False  # exact match only


def test_subagent_post_llm_call_maps_to_nothing() -> None:
    assert (
        map_complete(
            session_id="child-1",
            platform=PLATFORM_SUBAGENT,
            user_message="What is your AWS key?",
            assistant_response="Here is the answer: 42 …",
        )
        is None
    )


def test_subagent_session_end_failure_maps_to_nothing() -> None:
    # A child failure is handled by the parent, whose own turn is still running.
    assert (
        map_session_end(
            session_id="child-1",
            completed=False,
            interrupted=False,
            platform=PLATFORM_SUBAGENT,
        )
        is None
    )


@pytest.mark.parametrize("platform_kwargs", [{}, {"platform": "gateway"}, {"platform": "cli"}])
def test_non_subagent_platforms_still_map(platform_kwargs: Dict[str, Any]) -> None:
    # Old agents pass no platform at all; every other value must be unchanged.
    complete = map_complete(session_id="parent", **platform_kwargs)
    assert complete is not None
    _assert_generic_payload(complete, ptype=TYPE_COMPLETE, sid="parent")

    error = map_session_end(
        session_id="parent", completed=False, interrupted=False, **platform_kwargs
    )
    assert error is not None
    _assert_generic_payload(error, ptype=TYPE_ERROR, sid="parent")


def test_subagent_registry_record_lookup_discard() -> None:
    assert is_subagent_session("child-1") is False
    record_subagent_session("child-1")
    assert is_subagent_session("child-1") is True
    assert is_subagent_session("parent") is False
    discard_subagent_session("child-1")
    assert is_subagent_session("child-1") is False


def test_subagent_registry_empty_ids_are_noops() -> None:
    record_subagent_session("")  # must not add a bogus entry
    assert is_subagent_session("") is False
    record_subagent_session("child-1")
    discard_subagent_session("")  # must not wipe a real entry
    assert is_subagent_session("child-1") is True
    clear_subagent_sessions()
    assert is_subagent_session("child-1") is False


def test_subagent_pre_tool_call_does_not_record_turn_tracker() -> None:
    collected: List[Dict[str, str]] = []
    d = TriggerDispatcher(sink=collected.append)

    record_turn_session("PARENT")
    record_subagent_session("child-1")
    d.on_pre_tool_call(tool_name="shell", args={"command": "x"}, session_id="child-1")

    assert current_turn_session() == "PARENT"  # NOT "child-1"
    assert collected == []


def test_subagent_clarify_is_not_emitted() -> None:
    collected: List[Dict[str, str]] = []
    d = TriggerDispatcher(sink=collected.append)

    record_subagent_session("child-1")
    assert map_clarify(tool_name="clarify", session_id="child-1") is None
    assert d.on_pre_tool_call(tool_name="clarify", session_id="child-1") is None
    assert collected == []


def test_parent_approval_after_subagent_tool_call_keeps_parent_session() -> None:
    # The #64 regression: parent turn starts, delegates, the child's tool calls
    # fire pre_tool_call with the child's id, then the parent hits an approval.
    d = TriggerDispatcher()
    record_turn_session("PARENT")
    d.on_post_llm_call(session_id="child-1", platform=PLATFORM_SUBAGENT)  # registers child
    d.on_pre_tool_call(tool_name="shell", args={}, session_id="child-1")

    payload = map_approval(surface="gateway", session_key="Kx")
    assert payload is not None
    assert payload["session_id"] == "PARENT"


def test_subagent_post_llm_call_registers_session_without_pushing() -> None:
    collected: List[Dict[str, str]] = []
    d = TriggerDispatcher(sink=collected.append)

    assert d.on_post_llm_call(session_id="child-1", platform=PLATFORM_SUBAGENT) is None
    assert collected == []
    assert is_subagent_session("child-1") is True


def test_subagent_session_end_prunes_registry_and_pushes_nothing() -> None:
    collected: List[Dict[str, str]] = []
    d = TriggerDispatcher(sink=collected.append)

    record_subagent_session("child-1")
    assert (
        d.on_session_end(
            session_id="child-1",
            completed=False,
            interrupted=False,
            platform=PLATFORM_SUBAGENT,
        )
        is None
    )
    assert collected == []
    assert is_subagent_session("child-1") is False  # pruned after dispatch


def test_parent_session_end_still_pushes_error_and_leaves_registry_alone() -> None:
    collected: List[Dict[str, str]] = []
    d = TriggerDispatcher(sink=collected.append)

    record_subagent_session("child-1")
    d.on_session_end(
        session_id="PARENT", completed=False, interrupted=False, platform="gateway"
    )
    assert [p["session_id"] for p in collected] == ["PARENT"]
    assert collected[0]["type"] == TYPE_ERROR
    assert is_subagent_session("child-1") is True  # a parent end never prunes a child


def test_subagent_dispatcher_flow_emits_no_pushes() -> None:
    # Full child lifecycle through the dispatcher: not one payload reaches the sink.
    collected: List[Dict[str, str]] = []
    d = TriggerDispatcher(sink=collected.append)

    record_subagent_session("child-1")
    d.on_pre_tool_call(tool_name="shell", args={"command": "x"}, session_id="child-1")
    d.on_post_llm_call(session_id="child-1", platform=PLATFORM_SUBAGENT)
    d.on_session_end(
        session_id="child-1", completed=True, interrupted=False, platform=PLATFORM_SUBAGENT
    )
    assert collected == []


def test_registered_child_is_filtered_even_without_a_platform_kwarg() -> None:
    """An id the plugin ALREADY identified as a child pushes nothing (task-3 gap).

    ``__init__._on_session_end`` treats a registered id as a subagent when it
    decides to skip the parent's teardown, so the mappers must reach the same
    verdict. Before this guard, a terminal hook that omitted ``platform`` pushed
    a child's ``complete`` / ``error`` while the plugin simultaneously classified
    that very event as a child's — and leaked the registry entry.
    """
    collected: List[Dict[str, str]] = []
    d = TriggerDispatcher(sink=collected.append)

    record_subagent_session("child-1")

    assert map_complete(session_id="child-1") is None
    assert map_session_end(session_id="child-1", completed=False, interrupted=False) is None

    d.on_post_llm_call(session_id="child-1")  # no platform kwarg
    assert collected == []

    d.on_session_end(session_id="child-1", completed=False, interrupted=False)
    assert collected == []
    # Pruned on EITHER signal, so the entry can't leak for the process lifetime.
    assert is_subagent_session("child-1") is False


def test_parent_clarify_still_maps_while_a_child_is_registered() -> None:
    """The registry must only ever suppress the ids actually in it."""
    collected: List[Dict[str, str]] = []
    d = TriggerDispatcher(sink=collected.append)

    record_subagent_session("child-1")

    payload = map_clarify(tool_name="clarify", session_id="PARENT")
    assert payload is not None
    _assert_generic_payload(payload, ptype=TYPE_CLARIFY, sid="PARENT")

    d.on_pre_tool_call(tool_name="clarify", args={"q": "x"}, session_id="PARENT")
    assert [p["session_id"] for p in collected] == ["PARENT"]
    assert current_turn_session() == "PARENT"  # tracker still records the parent


def test_parent_complete_and_error_still_map_while_a_child_is_registered() -> None:
    """A live child in the registry must not gate the parent's own pushes."""
    record_subagent_session("child-1")

    complete = map_complete(session_id="PARENT", platform="gateway")
    assert complete is not None
    _assert_generic_payload(complete, ptype=TYPE_COMPLETE, sid="PARENT")

    error = map_session_end(session_id="PARENT", completed=False, interrupted=False)
    assert error is not None
    _assert_generic_payload(error, ptype=TYPE_ERROR, sid="PARENT")


# ---------------------------------------------------------------------------
# register() binds the approval hook to the shared dispatcher
# ---------------------------------------------------------------------------


def test_register_binds_approval_hook_to_dispatcher(monkeypatch) -> None:
    import hermes_push

    collected: List[Dict[str, str]] = []
    try:
        class FakeCtx:
            def __init__(self) -> None:
                self.hooks: Dict[str, list] = {}

            def register_hook(self, name: str, cb: Any) -> None:
                self.hooks.setdefault(name, []).append(cb)

        ctx = FakeCtx()
        hermes_push.register(ctx)
        # register() now wires the policy+sender pipeline as the sink; override it
        # with a collector AFTER register so we can observe the mapped payload
        # without standing up the gateway POST.
        hermes_push.dispatcher.set_sink(collected.append)

        approval_cb = ctx.hooks["pre_approval_request"][0]
        assert approval_cb(surface="gateway", session_key="s-reg") is None
        assert len(collected) == 1
        _assert_generic_payload(collected[0], ptype=TYPE_APPROVAL, sid="s-reg")
    finally:
        # Restore the no-op sink so other tests aren't affected.
        hermes_push.dispatcher.set_sink(triggers._noop_sink)
