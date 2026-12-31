"""Task-keyed terminal state and the key rules that address it.

The per-task environment overrides, the per-session cwd records and the subagent → parent
container aliases live here, together with the routed-profile key qualification — the lower module
``tools.user_device.binding`` can import without pulling ``tools.terminal_tool`` (its backends,
approval detection and the rest of the tool; upstream #181130).

``tools.terminal_tool`` re-exports every name below: ``tools.terminal_tool.<name>`` is the SAME
dict/lock object, so in-place mutations from either module stay visible (and ``clear()`` from a
test reset still reaches the helpers). Code in another module reads and writes these tables only
through the accessors below, so a test that swaps one out
(``monkeypatch.setattr(terminal_task_keys, "_session_cwd", {})``) reaches every reader.

Lazy imports stay lazy: ``hermes_constants`` and ``terminal_backends.local`` inside
:func:`_routed_home_task_key`, ``terminal_backends.hosted_scope`` inside :func:`_qualify_task_key`.
"""
from __future__ import annotations

import os
import threading
from typing import Any, Optional

from terminal_backends.config import profile_container_key
from tools.user_device.routes import machine_shell_chain

# Per-task environment overrides (never exposed to the model). RL/benchmark
# envs and ACP register a custom image / cwd for a task_id BEFORE the agent
# loop; sandbox creation consults this first, then the TERMINAL_* env vars.
_task_env_overrides: dict[str, dict[str, Any]] = {}

# Per-session cwd records: the durable source of truth for "which directory
# is THIS session in". Keyed by the raw session/task key, NOT the collapsed
# container id — the env is shared across sessions, so cwd state stored on
# it is a global mutable timeshared between sessions (the wrong-worktree bug
# class). Written after every completed command and on cwd-override
# registration; readers resolve against it before any env-side cwd.
_session_cwd: dict[str, str] = {}
_session_cwd_lock = threading.Lock()

# Subagent → parent container aliasing. delegate_task children have their own
# task_id but must share the PARENT's container; under per-session isolation
# the collapse-to-"default" shortcut no longer provides that, so the spawn
# site registers an explicit alias.
_container_aliases: dict[str, str] = {}
_container_alias_lock = threading.Lock()


# The three tables above are read and written only through these accessors, so a test that
# swaps one out (``monkeypatch.setattr(terminal_task_keys, "_task_env_overrides", {})``)
# reaches every reader in every module. Keys are taken as given: qualify with
# :func:`_qualify_task_key` where the caller addresses a session/task id.
def task_env_overrides(key: str) -> Optional[dict[str, Any]]:
    """Registered overrides for *key*, else None."""
    return _task_env_overrides.get(key)


def store_task_env_overrides(key: str, overrides: dict[str, Any]) -> None:
    """Register *overrides* under *key*."""
    _task_env_overrides[key] = overrides


def pop_task_env_overrides(key: str, default: Any = None) -> Any:
    """Drop and return the overrides registered under *key*."""
    return _task_env_overrides.pop(key, default)


def drop_container_alias(task_id: str) -> None:
    """Forget *task_id*'s child→parent container alias (task cleanup)."""
    with _container_alias_lock:
        _container_aliases.pop(task_id, None)


def _routed_home_task_key(profile_scoped: bool) -> Optional[str]:
    """Key for a session-less task serving a routed (non-launch) profile home, else None.

    A multiplexed host runs every profile's cron jobs without a session key; collapsing them all onto
    ``"default"`` made profile B's cron tool calls reuse the environment the launch profile's job
    created (its ``.env`` residue, its bridged ``TERMINAL_*``, its shell), so B ran with A's settings.
    Persistent Docker keys the profile name exactly like B's session-bound work, so B keeps ONE
    container instead of a second one per home path.
    """
    from hermes_constants import get_hermes_home_override, profile_name_for_home
    from terminal_backends.local import _is_routed_home

    override = get_hermes_home_override()
    if not override or not _is_routed_home(override):
        return None
    profile = profile_name_for_home(override) if profile_scoped else None
    if profile:
        return profile_container_key(profile)
    try:
        return f"home:{os.path.realpath(override)}"
    except OSError:
        return f"home:{override}"


def _qualify_task_key(key: str) -> str:
    """Prefix a session-derived key with the routed profile/home, or return it unchanged.

    A multiplexed host serves every profile in one process, and session ids are not
    profile-unique (a header-less API client's ``api-<digest>`` fingerprint, a DM chat id
    shared by two bots), so raw session keys in ``_active_environments`` / ``_session_cwd``
    would hand profile B the sandbox and cwd profile A created (#123989). Persistent Docker
    already keys the profile (branches 3/4); this covers the per-session keys. A hosted scope
    qualifies with its sandbox key, so two agents' identical task ids never share a record. CLI and
    single-profile gateways (no routed home) keep the historical raw key.
    """
    from terminal_backends.hosted_scope import current_sandbox_key
    scope = current_sandbox_key() or _routed_home_task_key(profile_scoped=True)
    return f"{scope}:{key}" if scope else key


def record_session_cwd(session_key: Optional[str], cwd: Optional[str]) -> None:
    """Record *cwd* as *session_key*'s working directory (after a completed
    command, or on workspace-override registration). None/empty keys collapse
    to ``"default"``; non-string / empty cwds are ignored. Keys are routed-profile
    qualified (:func:`_qualify_task_key`); the read/clear side qualifies identically."""
    if not isinstance(cwd, str) or not cwd.strip():
        return
    key = _qualify_task_key(str(session_key or "default"))
    with _session_cwd_lock:
        if _session_cwd.get(key) != cwd:
            _session_cwd[key] = cwd


def get_session_cwd(session_key: Optional[str]) -> Optional[str]:
    """Recorded cwd for *session_key*, or None. No fallback chain on purpose:
    callers decide what an absent record means. None/empty keys read ``"default"``."""
    with _session_cwd_lock:
        return _session_cwd.get(_qualify_task_key(str(session_key or "default")))


def clear_session_cwd(session_key: str) -> None:
    """Drop a session's cwd record (session teardown)."""
    with _session_cwd_lock:
        _session_cwd.pop(_qualify_task_key(session_key), None)


def register_container_alias(child_task_id: str, parent_task_id: Optional[str]) -> None:
    """Make *child_task_id* resolve to *parent_task_id*'s container (called at
    delegate_task spawn). A missing parent id aliases to ``"default"``."""
    if not child_task_id:
        return
    with _container_alias_lock:
        _container_aliases[child_task_id] = str(parent_task_id or "default")


def _resolve_container_alias(task_id: str) -> str:
    """Follow the child→parent alias chain (cycle-safe) for *task_id*."""
    seen = set()
    key = task_id
    with _container_alias_lock:
        while key in _container_aliases and key not in seen:
            seen.add(key)
            key = _container_aliases[key]
    return key


def _shell_state_chain(task_id: Optional[str]) -> tuple[str, ...]:
    """*task_id* plus its aliased ancestors, root excluded: a delegated child reads and
    writes its own shell snapshot, seeded from the nearest ancestor's (the root's is the
    environment's own). Empty for a task with no alias (#84536)."""
    if bound := machine_shell_chain(task_id):
        return bound
    chain: list[str] = []
    key = task_id
    with _container_alias_lock:
        while key and key in _container_aliases and key not in chain:
            chain.append(key)
            key = _container_aliases[key]
    return tuple(chain)
