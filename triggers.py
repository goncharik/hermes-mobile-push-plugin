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

Internal agent forks (delegated subagents, the curator) are filtered out
----------------------------------------------------------------------------
``delegate_task`` builds each subagent as a full ``AIAgent`` with
``platform="subagent"`` and its **own** ``session_id``, so it fires this same
hook set while the parent turn the user is actually waiting on is still running
(hermes-mobile #64) — and the parent's client-present / duration gates cannot
suppress that (no client is bound to the child session, and delegated tasks are
long). ``agent/curator.py`` forks the same way with ``platform="curator"``, onto
a session the iOS app has no list row for at all. The deny-list itself, the
old-agent fail-open rule and the precondition for widening it are stated ONCE,
above :data:`INTERNAL_PLATFORMS`.

Two signals, one verdict:

* ``platform`` — carried by ``pre_llm_call`` / ``post_llm_call`` /
  ``on_session_end``; read directly by :func:`map_complete` and
  :func:`map_session_end` (the only mappers whose hook carries one).
* the internal-session **registry** (:func:`record_internal_session` /
  :func:`is_internal_session` / :func:`discard_internal_session`), filed from the
  hooks that DO carry ``platform``. It is the ONLY signal on ``pre_tool_call``,
  which carries none — so :func:`map_clarify` and the dispatcher's turn-tracker
  guard read it — and it is what stops an id the plugin has already identified as
  a fork from pushing through a later event that omits ``platform``.

``__init__._on_session_end`` decides whether to skip the parent's teardown from
those same two signals, so the mappers and it must stay in lockstep: when they
disagreed, an end that omitted ``platform`` pushed a child's error while the
plugin simultaneously treated that very event as a child's and leaked the
registry entry. Against today's hermes-agent all three platform-carrying hooks
read the same ``getattr(agent, "platform", None) or ""``, so the registry arm is
defence against hook-kwarg drift — which ``pre_tool_call`` proves is a real
shape. It costs one dict lookup; **if you ever remove it, remove
``__init__._on_session_end``'s registry arm in the same commit** or the two
verdicts disagree again.

:func:`map_approval` is the deliberate exception — it never filters. An approval
blocks and needs the user regardless of who raised it.

Every drop is logged at DEBUG (:func:`_log_fork_suppression`, session id only —
never content), so "my pushes stopped" is diagnosable from agent.log.

Threading (measured against hermes-agent — read before trusting a guard)
----------------------------------------------------------------------------
A delegated child's whole ``run_conversation`` runs inside a
``DaemonThreadPoolExecutor`` worker: ``_run_single_child``
(``tools/delegate_tool.py``) builds a FRESH one-worker executor per child and
submits exactly one ``run_conversation`` into it, so it can enforce the child
timeout. The batch path's outer pool (whose workers ARE reused) only ever runs
``_run_single_child`` itself — the hooks fire one level down, on that inner
executor's own thread. So every hook a child fires runs on a DIFFERENT thread
from the parent's, and on a thread no other child has used:

* The **registry works** across that boundary (it is process-global), which is
  what makes the ``platform``-less ``pre_tool_call`` filterable at all.
* The **turn tracker is per-thread** (``ContextVar`` + ``threading.local``), so a
  child physically CANNOT overwrite the parent's entry: a worker thread starts
  with a fresh context and its own thread-local. The tracker guard in
  :meth:`TriggerDispatcher.on_pre_tool_call` and the teardown skip in
  ``__init__._on_session_end`` are therefore defence-in-depth for a host that
  runs a fork inline — NOT the mechanism keeping the parent's approval
  correlation intact today.
* Consequently an approval raised *inside* a child **never reads the parent
  chat's id**; it falls back to ``session_id`` / ``session_key``. Do not claim
  otherwise. Against the agent as it stands today the tracker it reads is simply
  EMPTY (fresh executor ⇒ fresh thread ⇒ fresh thread-local). The plugin does not
  control the agent's threading, so the guarantee is stated as the weaker
  "empty, or another FORK's id — never the parent's": were a host ever to run
  two children on one reused worker, the first child's cold-registry
  ``pre_tool_call`` (one that beat its own ``pre_llm_call``) would leave its id
  in that thread-local, and ``__init__._on_session_end`` skips a fork's teardown,
  so the second child would read a stale SIBLING's id. That shape is
  characterised — NOT observed in production — by
  ``test_reused_pool_worker_may_hold_a_stale_sibling_id_never_the_parent``, which
  asserts the invariant survives it. Both ids are forks the app has no row for,
  so the user-visible outcome is identical either way; the load-bearing half is
  "never the parent's".
  In practice a child's dangerous command is answered by the non-interactive
  callback installed into the worker thread — ``_subagent_auto_deny`` /
  ``_subagent_auto_approve`` — and fires with ``surface="cli"``, which
  :func:`map_approval` skips anyway.

Known gap — NOT fixed here (needs a hermes-agent change)
----------------------------------------------------------------------------
``agent/background_review.py`` forks a review ``AIAgent`` that INHERITS the
parent's ``platform`` and pins ``session_id`` to the parent's, then runs a full
``run_conversation`` on a daemon thread every few turns. At the hook boundary it
is indistinguishable from a real turn, so no platform/session filter can suppress
it: it still produces a second "Turn complete" push for the user's own session
~30s-2min after the real one, and its ``pre_llm_call`` / ``on_session_end`` still
reset and clear the parent's duration anchor. That is a second root cause behind
hermes-mobile #64. The upstream ask must be a signal the registry never consumes
(a ``fork=True`` / ``is_fork`` hook kwarg, or its own ``session_id``) and **not
merely a distinct ``platform``** — see the precondition above
:data:`INTERNAL_PLATFORMS` for why that would make things strictly worse.

This module keeps the mapping (hook kwargs → payload) separate from all I/O so
the suite can assert payloads without a running agent. The mappers are
**I/O-free but no longer pure**: :func:`map_complete`, :func:`map_session_end`
and :func:`map_clarify` read the process-global fork registry above, so a test
that exercises them must control it (the suite's autouse fixture drains it via
:func:`clear_internal_sessions`). Only :func:`map_approval` is a function of its kwargs
alone — modulo the per-thread turn tracker it falls back through.
"""

from __future__ import annotations

import contextvars
import logging
import threading
from collections import OrderedDict
from typing import Any, Callable, Dict, Optional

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
# Internal-fork detection + internal-session registry
# ---------------------------------------------------------------------------
#
# Why a registry at all, and why process-global: module docstring, fork +
# Threading sections. In short — ``pre_tool_call`` carries no ``platform``, and a
# child's hooks fire on a worker thread, so a per-thread store would be invisible
# exactly when it matters.
#
# It is HARD-bounded at ``_INTERNAL_SESSIONS_MAX`` with FIFO eviction rather than
# merely "bounded by the children actually running": ``on_session_end`` is NOT
# guaranteed to fire for every child (hermes-agent has early returns that never
# reach ``finalize_turn``, and ``delegate_task`` abandons a timed-out child's
# worker thread), so the prune path alone cannot bound the registry. Eviction is
# safe — session ids are ``timestamp_uuid`` and never reused, so the worst case
# of dropping the oldest entry is that a very old, still-running fork's
# ``platform``-less ``pre_tool_call`` stops being recognised, which is exactly
# the pre-registry behaviour.

# ``platform`` values that identify an INTERNAL agent fork — never a user-facing
# client. Only these exact values are filtered; anything else (including a
# missing kwarg) fails open, so older agents behave byte-identically to before.
#
#   * "subagent" — ``tools/delegate_tool.py`` (``delegate_task`` children).
#   * "curator"  — ``agent/curator.py`` (the skill-library curation fork). It
#     gets its OWN ``session_id``, so its "Turn complete" would push a session
#     the app has no row for and tapping it would strand the user in a spurious
#     empty chat.
#
# PRECONDITION — read before adding a value here. A platform may join this
# deny-list ONLY if that fork carries its OWN ``session_id``, never the
# parent's. ``__init__._on_pre_llm_call`` files an internal-platform event's
# session id into the registry below, and the three pushing mappers suppress
# ANY event whose id is registered — so a fork that shares the parent's id
# would register the PARENT, silently suppressing the user's own ``complete`` /
# ``error`` pushes for the whole fork run, and until FIFO eviction if that
# fork's ``on_session_end`` never fires (best-effort upstream). That turns "one
# spurious extra push" into "no pushes at all" — a strictly worse failure than
# the one being fixed. ``agent/background_review.py`` is exactly that shape (it
# pins ``review_agent.session_id = agent.session_id``), which is why the
# upstream ask for it is a fork signal that does NOT feed the registry — a
# ``fork=True`` / ``is_fork`` hook kwarg, or its own session id — and NOT merely
# a distinct ``platform``. The consequence is characterised (with the widening
# monkeypatched in, so it stays green if you really add one) by
# ``test_a_fork_sharing_the_parent_session_id_would_suppress_the_parent``; the
# assertion that actually FAILS on a widening is
# ``test_internal_platforms_is_the_single_deny_list``.
PLATFORM_SUBAGENT = "subagent"
PLATFORM_CURATOR = "curator"
INTERNAL_PLATFORMS = frozenset({PLATFORM_SUBAGENT, PLATFORM_CURATOR})

# Registry cap — an order of magnitude above any realistic concurrent fan-out
# (``delegation.max_children``), so eviction only ever bites entries the prune
# path has already leaked.
_INTERNAL_SESSIONS_MAX = 256

# An insertion-ordered set (the values are unused) so the cap can evict FIFO.
_internal_sessions: "OrderedDict[str, None]" = OrderedDict()
_internal_sessions_lock = threading.Lock()


def _is_internal_platform(kwargs: Dict[str, Any]) -> bool:
    """True when a hook's ``platform`` kwarg names an internal agent fork.

    Exact match against :data:`INTERNAL_PLATFORMS`, on a ``str`` **only**.
    Missing / empty / any other platform / any non-``str`` value → ``False``:
    fail open, so older agents that pass no ``platform`` behave exactly as
    before and a genuinely new *client* platform still pushes.

    The ``isinstance`` gate is the fail-open rule taken literally: an object is
    never coerced with ``str()`` first, so a future host passing something whose
    ``__str__`` happens to render ``"subagent"`` cannot silently suppress its
    pushes. A ``str`` subclass (e.g. a ``StrEnum`` member whose *value* is
    ``"subagent"``) does still match — that is a genuine fork, not a coincidence.
    """
    platform = kwargs.get("platform")
    if not isinstance(platform, str):
        return False
    return platform in INTERNAL_PLATFORMS


def is_internal_platform(**kwargs: Any) -> bool:
    """Kwargs-taking form of :func:`_is_internal_platform` (one shared body)."""
    return _is_internal_platform(kwargs)


def record_internal_session(session_id: str) -> None:
    """Remember ``session_id`` as belonging to an internal agent fork.

    No-op on an empty id (matches :func:`record_turn_session`). Re-recording an
    id refreshes its position; the oldest entry is evicted past
    ``_INTERNAL_SESSIONS_MAX`` so the registry can never grow without bound.

    CALLER PRECONDITION: only ever pass a fork's OWN session id, never the
    parent's — see the precondition above :data:`INTERNAL_PLATFORMS` for what
    registering a parent silently costs.
    """
    if not session_id:
        return
    sid = str(session_id)
    with _internal_sessions_lock:
        _internal_sessions.pop(sid, None)
        _internal_sessions[sid] = None
        while len(_internal_sessions) > _INTERNAL_SESSIONS_MAX:
            _internal_sessions.popitem(last=False)
    # Logged (id only, never content) so a "pushes stopped" report shows which
    # ids the plugin decided were forks — the deny-list can register a PARENT.
    logger.debug("hermes-push: internal fork session registered (session_id=%s)", sid)


def is_internal_session(session_id: str) -> bool:
    """True when ``session_id`` was recorded as an internal fork. Empty → False."""
    if not session_id:
        return False
    with _internal_sessions_lock:
        return str(session_id) in _internal_sessions


def discard_internal_session(session_id: str) -> None:
    """Forget an internal session id (called at that fork's ``on_session_end``)."""
    if not session_id:
        return
    with _internal_sessions_lock:
        _internal_sessions.pop(str(session_id), None)


def clear_internal_sessions() -> None:
    """Drop the whole registry (test hygiene; never needed in production)."""
    with _internal_sessions_lock:
        _internal_sessions.clear()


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


def hook_session_id(**kwargs: Any) -> str:
    """Kwargs-taking form of :func:`_hook_session_id` (one shared body).

    Public so ``__init__``'s hook handlers resolve an event's session id through
    the very helper the mappers use, rather than re-deriving it — the two must
    never disagree about which session an event belongs to (they now share the
    fork verdict, which is keyed on that id).
    """
    return _hook_session_id(kwargs)


# ---------------------------------------------------------------------------
# Mappers (hook kwargs → payload, or None to skip)
# ---------------------------------------------------------------------------


def _log_fork_suppression(event: str, session_id: str, signal: str) -> None:
    """DEBUG-log a push dropped because its session belongs to an internal fork.

    Every other decision in the plugin logs its verdict (``_approval_session_id``
    its id source, ``__init__._pipeline`` every policy suppression); this is what
    makes a "my pushes stopped" report diagnosable from agent.log — including the
    failure mode where a deny-listed fork sharing the parent's id suppresses the
    PARENT (see the precondition on :data:`INTERNAL_PLATFORMS`). Logs the
    non-secret session id only, never content (privacy rule).
    """
    logger.debug(
        "hermes-push: suppressed %s for internal fork (session_id=%s, signal=%s)",
        event,
        session_id,
        signal,
    )


def _pushable_session_id(event: str, kwargs: Dict[str, Any]) -> Optional[str]:
    """Shared tail of the three pushing mappers: the id to push for, or ``None``.

    ``None`` when the hook carries no usable session id, or when that id is a
    known internal fork — the registry signal, which is :func:`map_clarify`'s
    ONLY one and which keeps every mapper's verdict in lockstep with
    ``__init__._on_session_end``'s (module docstring, fork section).
    """
    session_id = _hook_session_id(kwargs)
    if not session_id:
        return None
    if is_internal_session(session_id):
        _log_fork_suppression(event, session_id, "registry")
        return None
    return session_id


def map_approval(**kwargs: Any) -> Optional[Dict[str, str]]:
    """Map a ``pre_approval_request`` hook invocation → payload, or skip.

    Skips CLI-only approvals (``surface != "gateway"``) — those are handled at
    the terminal and need no push. Returns ``None`` when skipped.

    Deliberately does NOT filter internal-fork sessions, unlike the three other
    mappers: an approval BLOCKS and needs the user regardless of who raised it.
    Do not "complete the pattern" with an :func:`is_internal_session` check here
    (hermes-mobile #64). It does NOT promise the parent chat's id either — the
    tracker only correlates approvals raised on the same thread as the turn that
    recorded it; see the module docstring's Threading note for what a
    child-raised approval actually resolves to.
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

    An internal fork maps to ``None`` (module docstring, fork section): the
    ``platform`` gate first — the cheapest one, and it keeps the payload away
    from the policy entirely — then the registry, via
    :func:`_pushable_session_id`.
    """
    if _is_internal_platform(kwargs):
        _log_fork_suppression(TYPE_COMPLETE, _hook_session_id(kwargs), "platform")
        return None
    session_id = _pushable_session_id(TYPE_COMPLETE, kwargs)
    if session_id is None:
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

    ``pre_tool_call`` carries no ``platform``, so the registry (via
    :func:`_pushable_session_id`) is this mapper's ONLY fork signal. Subagents
    are built with ``clarify_callback=None`` so a fork clarify should be
    impossible — the skip is belt-and-braces.
    """
    if str(kwargs.get("tool_name") or "") != _CLARIFY_TOOL_NAME:
        return None
    session_id = _pushable_session_id(TYPE_CLARIFY, kwargs)
    if session_id is None:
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

    An internal fork maps to ``None`` (module docstring, fork section) on either
    signal — ``platform`` here, the registry via :func:`_pushable_session_id`: a
    child's failure is handled by the parent, whose own turn is still running and
    whose own ``on_session_end`` still pushes if it genuinely fails. The fork
    gates run AFTER the success/interrupt skip (unlike :func:`map_complete`,
    where the platform gate is first): every fork end would otherwise log a
    "suppressed error" line for an event that was never going to push anyway.
    Both orders return ``None`` for the same events.
    """
    completed = bool(kwargs.get("completed"))
    interrupted = bool(kwargs.get("interrupted"))
    if completed or interrupted:
        return None
    if _is_internal_platform(kwargs):
        _log_fork_suppression(TYPE_ERROR, _hook_session_id(kwargs), "platform")
        return None
    session_id = _pushable_session_id(TYPE_ERROR, kwargs)
    if session_id is None:
        return None
    return make_payload(TYPE_ERROR, session_id)


# ---------------------------------------------------------------------------
# Trigger dispatcher — owns the sink, wires the hook callbacks
# ---------------------------------------------------------------------------


class TriggerDispatcher:
    """Owns the push sink and turns surfaced events into payloads.

    Wires the ``pre_approval_request`` / ``pre_tool_call`` / ``post_llm_call`` /
    ``on_session_end`` hook callbacks (``pre_llm_call`` is handled in
    ``__init__``, which owns the policy). Each mapped payload is handed to the
    injectable ``sink``; the default no-op makes the dispatcher safe to attach
    before the pipeline is wired. The dispatcher never raises into the host — a
    sink failure is logged and swallowed so it can never disrupt a turn.

    Beyond mapping it owns two pieces of correlation state: the current-turn
    tracker write on ``pre_tool_call`` (skipped for a known internal fork) and
    the internal-session registry's record/prune bookkeeping.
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
        EXCEPT for a known internal-fork session, whose tool calls would
        otherwise overwrite the tracker with the fork's id and mis-route the
        parent's approval push (hermes-mobile #64). The guard is
        defence-in-depth, not the live mechanism (module docstring, Threading);
        it IS load-bearing for a host that runs a fork inline.

        The session id is resolved with :func:`_hook_session_id`, the same helper
        :func:`map_clarify` uses, so the guard and the mapping can never disagree
        about which id this event belongs to.
        """
        session_id = _hook_session_id(kwargs)
        if not is_internal_session(session_id):
            record_turn_session(session_id)
        self._emit_payload(map_clarify(**kwargs))
        return None

    # -- turn-complete hook ----------------------------------------------

    def on_post_llm_call(self, **kwargs: Any) -> None:
        """``post_llm_call`` hook callback (observer; returns None).

        Maps a successful turn to a generic ``complete`` payload and feeds the
        sink. Reads only ``session_id`` — never the message content kwargs.

        An internal fork's turn produces no payload (see :func:`map_complete`);
        its session id is filed in the registry first, so even a fork whose
        ``pre_llm_call`` we missed still self-identifies in time to keep the
        approval turn-tracker clean.
        """
        if _is_internal_platform(kwargs):
            record_internal_session(_hook_session_id(kwargs))
        self._emit_payload(map_complete(**kwargs))
        return None

    # -- session-end (error) hook ----------------------------------------

    def on_session_end(self, **kwargs: Any) -> None:
        """``on_session_end`` hook callback (observer; returns None).

        Maps a genuine turn failure to an ``error`` payload and feeds the sink
        (success / interrupt produce nothing). The plugin separately clears the
        policy's turn-start anchor here (see ``__init__``).

        An internal fork's session produces no payload (see
        :func:`map_session_end`) and is pruned from the registry afterwards — the
        fork is over. A fork is recognised by EITHER signal: its ``platform``
        kwarg or an id already registered (an end that omits ``platform`` must
        still prune, or the entry lingers until the FIFO cap evicts it).

        The prune runs in a ``finally`` rather than after the dispatch. Today
        that is belt-and-braces — :func:`map_session_end` returns ``None`` for
        exactly the events whose id is pending a prune, so the sink is never
        reached on that path — but ``_emit_payload`` swallows only ``Exception``,
        and the pairing must not silently depend on that coincidence.
        """
        session_id = _hook_session_id(kwargs)
        is_internal = _is_internal_platform(kwargs) or is_internal_session(session_id)
        try:
            self._emit_payload(map_session_end(**kwargs))
        finally:
            if is_internal:
                discard_internal_session(session_id)
        return None
