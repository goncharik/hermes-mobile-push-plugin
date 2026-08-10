"""Trigger hooks → generic push-payload mapping.

This is the *mapping* layer of the plugin. It turns each trigger event the iOS
app cares about into a generic, privacy-safe payload dict and hands it to an
injectable **sink** (a callback). The suppression policy (``policy.py``) and the
outbound POST to the gateway (``sender.py``) plug in behind that sink.

Privacy rule (hard requirement)
-------------------------------
Only a generic ``{type, session_id, title, body, thread_id}`` ever leaves this
plugin. We **never** copy message content, tool args, reasoning text, the
approval command, the assistant response, or conversation history into the
payload. ``title``/``body`` are fixed constants (see :data:`TITLES` /
:data:`BODIES`) so tests can assert them and a future translator has one place to
look. The real content is fetched in-app over Tailscale once the user taps the
notification.

How the events surface (verified against hermes-agent — see STEP 0 findings)
----------------------------------------------------------------------------
* **approval** — the ``pre_approval_request`` hook (``tools/approval.py``). An
  *observer* hook fired both for CLI prompts and gateway/remote approvals,
  exposing ``surface`` ("cli" | "gateway") and ``session_key``. NOTE:
  ``session_key`` is a *source-derived* key that diverges from the gateway
  ``session_id`` (== ``agent.session_id``) the iOS app opens chats by — the hook
  carries NO ``session_id`` of its own. So we correlate the approval to the
  current turn's real ``session_id`` recorded earlier in the same turn (via
  ``pre_llm_call`` / ``pre_tool_call``; see :func:`current_turn_session`), and
  only fall back to ``session_id`` / ``session_key`` if that tracker is empty. We
  push only for gateway/remote surfaces and ignore CLI-only requests.

* **complete** — the ``post_llm_call`` hook (``agent/conversation_loop.py``),
  fired once per turn after the tool-loop finishes and a final assistant
  response is produced, in BOTH CLI and gateway. We read ONLY ``session_id``
  from it (never ``user_message`` / ``assistant_response`` / ``conversation_history``).

* **error** — the ``on_session_end`` hook (``agent/conversation_loop.py``),
  fired at the end of every ``run_conversation()`` call. We push only on a
  genuine failure (``completed is False AND interrupted is False``); success is
  already covered by ``post_llm_call`` and interrupts are user-initiated.

* **clarify** — the ``pre_tool_call`` hook (``model_tools.py`` /
  ``agent/tool_executor.py``), an *observer* hook fired for EVERY tool call in
  BOTH CLI and gateway with ``tool_name`` / ``args`` / ``session_id``. We filter
  to ``tool_name == "clarify"`` (the clarify tool fires this BEFORE the user is
  prompted) and push a generic ``clarify``. We read ONLY ``session_id`` — never
  the clarify ``question`` / ``choices`` / args. The hook may return a block
  directive, but we are an observer and always return ``None``.

Subagents (delegated tasks) are filtered out
----------------------------------------------------------------------------
``delegate_task`` builds each subagent as a full ``AIAgent`` with
``platform="subagent"`` and its **own** ``session_id``. The child runs the same
conversation loop, so it fires the same ``pre_llm_call`` / ``post_llm_call`` /
``on_session_end`` hooks — which would push a "Turn complete" while the parent
turn the user is actually waiting on is still running (hermes-mobile #64). The
parent's own client-present / duration gates can't suppress those (no client is
bound to the child session, and delegated tasks are long).

So this module filters at the mapping layer:

* ``post_llm_call`` / ``on_session_end`` carry ``platform``; a value of exactly
  ``"subagent"`` (:data:`PLATFORM_SUBAGENT`) maps to ``None`` — no ``complete``
  and no ``error`` push. A child failure is handled by the parent, whose own
  turn is still running and whose own end-of-turn event still pushes.
* ``pre_tool_call`` carries NO ``platform`` of its own, so a subagent's tool
  calls would overwrite the current-turn tracker with the child's session id and
  mis-route the next **approval** push to a chat with no approval card. A
  module-level registry of known subagent session ids
  (:func:`record_subagent_session` / :func:`is_subagent_session` /
  :func:`discard_subagent_session`), populated from the hooks that DO carry
  ``platform``, lets the dispatcher skip both the tracker write and the clarify
  mapping for those sessions.
* All four mappers therefore agree on what a child is: ``map_complete`` and
  ``map_session_end`` consult the registry as well as ``platform``, so an id the
  plugin has already identified as a child cannot push a ``complete`` / ``error``
  through a later event that happens to omit ``platform`` — the same verdict
  ``__init__._on_session_end`` uses to skip the parent's teardown.
* Approval pushes for subagent commands are deliberately KEPT — they block and
  need the user — and with the tracker guard they carry the parent chat's id,
  where the approval card actually appears.

Backward compatibility: only an exact ``platform == "subagent"`` is filtered.
An event with no ``platform`` kwarg at all (older agents) or any other platform
value behaves exactly as before — fail open, notify.

This module keeps the *pure* mapping (hook kwargs → payload) separate from any
I/O so the suite can assert payloads without a running agent.
"""

from __future__ import annotations

import contextvars
import logging
import threading
from typing import Any, Callable, Dict, Optional, Set

logger = logging.getLogger(__name__)

# A push payload sink: receives one mapped payload, returns nothing. B4 (policy)
# and B5 (sender) compose behind this. For B3 the default is a no-op.
PushSink = Callable[[Dict[str, str]], None]


def _noop_sink(_payload: Dict[str, str]) -> None:
    """Default sink — drops payloads. Replaced by the policy/sender in B4/B5."""
    return None


# ---------------------------------------------------------------------------
# Current-turn session tracker
# ---------------------------------------------------------------------------
#
# The ``pre_approval_request`` hook carries NO ``session_id`` — only a
# source-derived ``session_key`` that diverges from the gateway
# ``session_id`` (== ``agent.session_id``) the iOS app opens chats by. But the
# plugin DOES see the real ``session_id`` earlier in the same turn
# (``pre_llm_call`` / ``pre_tool_call`` both fire before an approval). We stash
# it here so :func:`map_approval` can correlate the approval to the right chat.
#
# Belt-and-suspenders: we can't be sure whether the hooks run in the async
# context or a thread-pool worker, so we record into BOTH a ``ContextVar`` and a
# ``threading.local()`` and read the first non-empty on the way out.

_turn_session_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "hermes_push_turn_session", default=""
)
_turn_session_local = threading.local()


def record_turn_session(session_id: str) -> None:
    """Record the current turn's real ``session_id`` (both contextvar + thread-local).

    Called from ``pre_llm_call`` / ``pre_tool_call`` (which DO receive the real
    ``agent.session_id``). No-op on an empty id so a stray call can't wipe a good
    value mid-turn.
    """
    if not session_id:
        return
    sid = str(session_id)
    _turn_session_var.set(sid)
    _turn_session_local.session_id = sid


def current_turn_session() -> str:
    """Read the current turn's recorded ``session_id`` (contextvar → thread-local → "")."""
    sid = _turn_session_var.get()
    if sid:
        return sid
    return str(getattr(_turn_session_local, "session_id", "") or "")


def clear_turn_session() -> None:
    """Best-effort clear the turn tracker (hygiene; called on ``on_session_end``).

    The primary correctness mechanism is overwriting the value each turn via
    ``pre_llm_call``; this just avoids leaking a stale id across turns.
    """
    _turn_session_var.set("")
    _turn_session_local.session_id = ""


# ---------------------------------------------------------------------------
# Subagent detection + subagent-session registry
# ---------------------------------------------------------------------------
#
# ``delegate_task`` runs each subagent as its own ``AIAgent`` with
# ``platform="subagent"`` and its own ``session_id`` (see module docstring). The
# hooks that carry ``platform`` can be filtered directly; ``pre_tool_call``
# cannot (it has no ``platform``), so we remember which session ids belong to a
# subagent as soon as a platform-carrying hook identifies one.
#
# The set is bounded by the number of concurrently-running children: an id is
# recorded at the child's turn start (or any later subagent-platform event) and
# discarded at that child's ``on_session_end``.

# The exact ``platform`` value hermes-agent gives a delegated subagent. Only this
# value is filtered — anything else (including a missing kwarg) fails open.
PLATFORM_SUBAGENT = "subagent"

_subagent_sessions: Set[str] = set()
_subagent_sessions_lock = threading.Lock()


def is_subagent_platform(**kwargs: Any) -> bool:
    """True when a hook's ``platform`` kwarg is exactly ``"subagent"``.

    Missing / empty / any other platform → ``False`` (fail open, so older agents
    that pass no ``platform`` behave exactly as before).
    """
    return str(kwargs.get("platform") or "") == PLATFORM_SUBAGENT


def _is_subagent_platform(kwargs: Dict[str, Any]) -> bool:
    """Dict-taking form of :func:`is_subagent_platform` (internal helper)."""
    return str(kwargs.get("platform") or "") == PLATFORM_SUBAGENT


def record_subagent_session(session_id: str) -> None:
    """Remember ``session_id`` as belonging to a delegated subagent.

    No-op on an empty id (matches :func:`record_turn_session`).
    """
    if not session_id:
        return
    with _subagent_sessions_lock:
        _subagent_sessions.add(str(session_id))


def is_subagent_session(session_id: str) -> bool:
    """True when ``session_id`` was recorded as a subagent session. Empty → False."""
    if not session_id:
        return False
    with _subagent_sessions_lock:
        return str(session_id) in _subagent_sessions


def discard_subagent_session(session_id: str) -> None:
    """Forget a subagent session id (called at that child's ``on_session_end``)."""
    if not session_id:
        return
    with _subagent_sessions_lock:
        _subagent_sessions.discard(str(session_id))


def clear_subagent_sessions() -> None:
    """Drop the whole registry (test hygiene; never needed in production)."""
    with _subagent_sessions_lock:
        _subagent_sessions.clear()


# ---------------------------------------------------------------------------
# Payload type tags + generic (content-free) copy
# ---------------------------------------------------------------------------

# The payload ``type`` values, matching the gateway-fn / iOS contract.
# ``clarify`` is produced from the ``pre_tool_call`` hook filtered to the clarify
# tool (see module docstring / :func:`map_clarify`).
TYPE_APPROVAL = "approval"
TYPE_CLARIFY = "clarify"
TYPE_COMPLETE = "complete"
TYPE_ERROR = "error"

# Generic, content-free copy. Centralized so tests assert exact strings and a
# future localizer has a single source of truth. NEVER interpolate event data
# into these (privacy rule).
TITLES: Dict[str, str] = {
    TYPE_APPROVAL: "Approval needed",
    TYPE_CLARIFY: "Input needed",
    TYPE_COMPLETE: "Turn complete",
    TYPE_ERROR: "Hermes hit an error",
}

BODIES: Dict[str, str] = {
    TYPE_APPROVAL: "Hermes needs your approval",
    TYPE_CLARIFY: "Hermes needs more information",
    TYPE_COMPLETE: "Hermes finished the turn",
    TYPE_ERROR: "Hermes ran into a problem",
}

# The approval surfaces we push for. CLI-interactive approvals are answered at
# the terminal, so they never need a phone notification.
_REMOTE_APPROVAL_SURFACES = frozenset({"gateway"})

# The tool whose ``pre_tool_call`` we treat as a clarify / input-needed event.
# ``pre_tool_call`` fires for EVERY tool, so we filter cheaply on this name first.
_CLARIFY_TOOL_NAME = "clarify"


# ---------------------------------------------------------------------------
# Pure payload builder
# ---------------------------------------------------------------------------


def make_payload(payload_type: str, session_id: str) -> Dict[str, str]:
    """Build a generic, content-free push payload.

    ``thread_id`` mirrors ``session_id`` so APNs can collapse a session's
    notifications. Raises ``ValueError`` on an unknown type — callers map to a
    known tag first.
    """
    if payload_type not in TITLES:
        raise ValueError(f"unknown push payload type: {payload_type!r}")
    return {
        "type": payload_type,
        "session_id": session_id,
        "title": TITLES[payload_type],
        "body": BODIES[payload_type],
        # session_id doubles as the APNs collapse / thread id.
        "thread_id": session_id,
    }


# ---------------------------------------------------------------------------
# session_id extraction helpers
# ---------------------------------------------------------------------------


def _approval_session_id(kwargs: Dict[str, Any]) -> str:
    """Resolve the session id for a ``pre_approval_request`` hook.

    ``pre_approval_request`` carries NO ``session_id`` of its own — only a
    source-derived ``session_key`` that DIVERGES from the gateway ``session_id``
    (== ``agent.session_id``) the iOS app opens chats by. Using ``session_key``
    made the approval push carry the wrong id, so tapping it only landed on the
    sessions list. We resolve in this priority, first non-empty wins:

    1. :func:`current_turn_session` — the real ``session_id`` recorded earlier in
       the same turn by ``pre_llm_call`` / ``pre_tool_call`` (matches ``complete``).
    2. ``kwargs["session_id"]`` — in case a future host passes it directly.
    3. ``kwargs["session_key"]`` — last-resort fallback so nothing regresses if
       the turn tracker is somehow empty.

    Logs which source supplied the id (label + the non-secret session id only) so
    on-device misbehaviour is diagnosable from agent.log.
    """
    tracked = current_turn_session()
    if tracked:
        logger.info(
            "hermes-push: approval session id from turn-tracker (session_id=%s)",
            tracked,
        )
        return tracked

    explicit = str(kwargs.get("session_id") or "")
    if explicit:
        logger.info(
            "hermes-push: approval session id from session_id kwarg (session_id=%s)",
            explicit,
        )
        return explicit

    key = str(kwargs.get("session_key") or "")
    if key:
        logger.info(
            "hermes-push: approval session id from session_key fallback (session_id=%s)",
            key,
        )
    return key


def _hook_session_id(kwargs: Dict[str, Any]) -> str:
    """Pull ``session_id`` from a ``post_llm_call`` / ``on_session_end`` hook.

    Both fire with ``session_id=agent.session_id`` — the id the iOS app opens
    chats by and the WS frame carries, so push threads collapse correctly. (This
    is NOT the same as ``pre_approval_request``\\'s source-derived ``session_key``;
    see :func:`_approval_session_id`.) We read ONLY the id — never message content.
    """
    sid = kwargs.get("session_id") or kwargs.get("session_key") or ""
    return str(sid)


# ---------------------------------------------------------------------------
# Mappers (hook kwargs → payload, or None to skip)
# ---------------------------------------------------------------------------


def map_approval(**kwargs: Any) -> Optional[Dict[str, str]]:
    """Map a ``pre_approval_request`` hook invocation → payload, or skip.

    Skips CLI-only approvals (``surface != "gateway"``) — those are handled at
    the terminal and need no push. Returns ``None`` when skipped.
    """
    surface = str(kwargs.get("surface") or "")
    if surface not in _REMOTE_APPROVAL_SURFACES:
        return None
    session_id = _approval_session_id(kwargs)
    if not session_id:
        # The gateway rejects an empty session_id (400) and the sender then gives up
        # silently. Skip the push entirely rather than emit a payload that will be dropped.
        return None
    return make_payload(TYPE_APPROVAL, session_id)


def map_complete(**kwargs: Any) -> Optional[Dict[str, str]]:
    """Map a ``post_llm_call`` hook invocation → a generic ``complete`` payload.

    Fired once per successful turn (CLI + gateway). Reads ONLY ``session_id`` —
    NEVER ``user_message`` / ``assistant_response`` / ``conversation_history``
    (privacy rule). Returns ``None`` if no session id is available.

    Delegated **subagent** turns (``platform == "subagent"``) map to ``None``:
    the parent turn the user is waiting on is still running, so a child's
    completion is noise (hermes-mobile #64). Checked first — it is the cheapest
    gate and keeps the payload away from the policy entirely. A session id
    already known to be a child (:func:`is_subagent_session`) is filtered too,
    so an event that omits ``platform`` cannot slip a child's "Turn complete"
    past a registry that has already identified it.
    """
    if _is_subagent_platform(kwargs):
        return None
    session_id = _hook_session_id(kwargs)
    if not session_id:
        return None
    if is_subagent_session(session_id):
        return None
    return make_payload(TYPE_COMPLETE, session_id)


def map_clarify(**kwargs: Any) -> Optional[Dict[str, str]]:
    """Map a ``pre_tool_call`` hook invocation → a generic ``clarify`` payload.

    ``pre_tool_call`` fires for EVERY tool call (CLI + gateway), so we filter
    cheaply on ``tool_name == "clarify"`` first and skip everything else. The
    clarify tool fires this hook BEFORE the user is prompted — exactly the
    "input needed" moment we want to surface.

    Reads ONLY ``session_id`` — NEVER the clarify ``question`` / ``choices`` /
    ``args`` (privacy rule). Returns ``None`` for any non-clarify tool or when no
    session id is available.

    ``pre_tool_call`` carries no ``platform``, so a delegated subagent is
    detected via the session registry (:func:`is_subagent_session`) instead.
    Subagents are built with ``clarify_callback=None`` so a subagent clarify
    should be impossible — the skip is belt-and-braces.
    """
    if str(kwargs.get("tool_name") or "") != _CLARIFY_TOOL_NAME:
        return None
    session_id = _hook_session_id(kwargs)
    if not session_id:
        return None
    if is_subagent_session(session_id):
        return None
    return make_payload(TYPE_CLARIFY, session_id)


def map_session_end(**kwargs: Any) -> Optional[Dict[str, str]]:
    """Map an ``on_session_end`` hook invocation → an ``error`` payload, or skip.

    ``on_session_end`` fires at the end of EVERY ``run_conversation()`` call —
    success, failure, and interrupt alike. We map to an ``error`` push ONLY on a
    genuine failure (``completed is False AND interrupted is False``):

    * success → ``post_llm_call`` already produced a ``complete`` push, so skip.
    * interrupted → user-initiated stop; never notify.

    Reads only ``completed`` / ``interrupted`` / ``session_id`` — never content.

    Delegated **subagent** sessions (``platform == "subagent"``) map to ``None``:
    a child's failure is handled by the parent, whose own turn is still running
    and whose own ``on_session_end`` still pushes if it genuinely fails. A
    session id already known to be a child (:func:`is_subagent_session`) is
    filtered too — ``__init__._on_session_end`` treats a registered id as a
    subagent when deciding whether to run the parent's teardown, so the mapper
    must reach the same verdict or an event that omits ``platform`` would push a
    child's error while the plugin simultaneously treats it as a child.
    """
    if _is_subagent_platform(kwargs):
        return None
    completed = bool(kwargs.get("completed"))
    interrupted = bool(kwargs.get("interrupted"))
    if completed or interrupted:
        return None
    session_id = _hook_session_id(kwargs)
    if not session_id:
        return None
    if is_subagent_session(session_id):
        return None
    return make_payload(TYPE_ERROR, session_id)


# ---------------------------------------------------------------------------
# Trigger dispatcher — owns the sink, wires the hook callbacks
# ---------------------------------------------------------------------------


class TriggerDispatcher:
    """Owns the push sink and turns surfaced events into payloads.

    Wires the ``pre_approval_request`` / ``post_llm_call`` / ``on_session_end``
    hook callbacks. Each mapped payload is handed to the injectable ``sink``; the
    default no-op makes the dispatcher safe to attach before the pipeline is
    wired. The dispatcher never raises into the host — a sink failure is logged
    and swallowed so it can never disrupt a turn.
    """

    def __init__(self, sink: Optional[PushSink] = None) -> None:
        self._sink: PushSink = sink or _noop_sink

    def set_sink(self, sink: PushSink) -> None:
        """Replace the payload sink (used by B4/B5 wiring and by tests)."""
        self._sink = sink

    def _emit_payload(self, payload: Optional[Dict[str, str]]) -> None:
        if payload is None:
            return
        try:
            self._sink(payload)
        except Exception as exc:  # never let a sink error reach the host
            logger.warning("hermes-push: push sink failed: %s", exc)

    # -- approval hook ----------------------------------------------------

    def on_pre_approval_request(self, **kwargs: Any) -> None:
        """``pre_approval_request`` hook callback (observer; returns None).

        Maps gateway-surface approvals to a payload and feeds the sink. CLI
        approvals are skipped. Always returns ``None`` so it can never alter the
        host's approval flow.
        """
        self._emit_payload(map_approval(**kwargs))
        return None

    # -- clarify (pre_tool_call) hook ------------------------------------

    def on_pre_tool_call(self, **kwargs: Any) -> None:
        """``pre_tool_call`` hook callback (observer; returns None).

        Filters to the clarify tool and maps it to a generic ``clarify``
        payload, feeding the sink. Every other tool is ignored. Reads only
        ``session_id`` — never the clarify args. Always returns ``None`` so it
        can never block the tool (we are an observer, not a gatekeeper).

        Also records the turn's real ``session_id`` for the current-turn tracker
        so a following ``pre_approval_request`` (which lacks a usable id) can
        correlate to the right chat. This runs for EVERY tool, not just clarify —
        EXCEPT for a known subagent session: ``pre_tool_call`` has no
        ``platform``, so a delegated child's tool calls would otherwise overwrite
        the tracker with the child's id and mis-route the parent's approval push
        to a chat with no approval card (hermes-mobile #64).
        """
        session_id = str(kwargs.get("session_id") or "")
        if not is_subagent_session(session_id):
            record_turn_session(session_id)
        self._emit_payload(map_clarify(**kwargs))
        return None

    # -- turn-complete hook ----------------------------------------------

    def on_post_llm_call(self, **kwargs: Any) -> None:
        """``post_llm_call`` hook callback (observer; returns None).

        Maps a successful turn to a generic ``complete`` payload and feeds the
        sink. Reads only ``session_id`` — never the message content kwargs.

        A delegated **subagent** turn produces no payload (see
        :func:`map_complete`); its session id is recorded in the subagent
        registry first, so even a child whose ``pre_llm_call`` we missed still
        self-identifies in time to keep the approval turn-tracker clean.
        """
        if _is_subagent_platform(kwargs):
            record_subagent_session(_hook_session_id(kwargs))
        self._emit_payload(map_complete(**kwargs))
        return None

    # -- session-end (error) hook ----------------------------------------

    def on_session_end(self, **kwargs: Any) -> None:
        """``on_session_end`` hook callback (observer; returns None).

        Maps a genuine turn failure to an ``error`` payload and feeds the sink
        (success / interrupt produce nothing). The plugin separately clears the
        policy's turn-start anchor here (see ``__init__``).

        A delegated **subagent** session produces no payload (see
        :func:`map_session_end`) and is pruned from the subagent registry
        afterwards — the child is over, so the set stays bounded by the children
        actually running. A child is recognised by EITHER signal: its
        ``platform`` kwarg or an id already in the registry (an end that omits
        ``platform`` must still prune, or the entry would leak for the life of
        the process and keep suppressing a *reused* id forever).
        """
        session_id = _hook_session_id(kwargs)
        is_subagent = _is_subagent_platform(kwargs) or is_subagent_session(session_id)
        if is_subagent:
            record_subagent_session(session_id)
        self._emit_payload(map_session_end(**kwargs))
        if is_subagent:
            discard_subagent_session(session_id)
        return None
