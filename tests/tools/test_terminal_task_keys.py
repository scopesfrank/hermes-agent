"""Task-keyed terminal state and the user-device binding built on it (upstream #181130).

``tools.user_device.binding`` reads the terminal's key rules, session cwds and container aliases
from ``tools.terminal_task_keys``, so a ``tui_gateway`` import no longer pulls
``tools.terminal_tool`` (approval detection and the whole terminal stack). These tests pin the
binding lifecycle, delegated-child aliases, the routed-profile separation (#123989) and the
startup import isolation into a fresh process.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


def _route(device_id: str = "dev-1"):
    return SimpleNamespace(descriptor={"device_id": device_id})


@pytest.fixture
def clean_state():
    """Fresh terminal tables and an empty device-route registry for one test.

    Emptied in place, never rebound: ``tools.terminal_tool`` re-exports the same dicts by
    reference, so a rebind would leave it holding a table the helpers no longer read.
    """
    from tools import terminal_task_keys as keys
    from tools.user_device import binding, routes

    tables = (keys._task_env_overrides, keys._session_cwd, keys._container_aliases)
    saved = [dict(table) for table in tables]
    for table in tables:
        table.clear()
    binding._turn_routes.clear()
    routes._env_routes.clear()
    yield keys
    for table, before in zip(tables, saved):
        table.clear()
        table.update(before)
    binding._turn_routes.clear()
    routes._env_routes.clear()


class TestTurnRouteLifecycle:
    def test_bind_replace_stale_unbind_and_other_task(self, clean_state):
        from tools.user_device.binding import bind_turn_route, route_for_task, unbind_turn_route

        first, second = _route("dev-1"), _route("dev-2")
        token_first = bind_turn_route("chat-a", first)
        assert route_for_task("chat-a") is first
        assert route_for_task("chat-b") is None
        assert route_for_task(None) is None

        token_second = bind_turn_route("chat-a", second)  # a newer turn replaces the binding
        assert route_for_task("chat-a") is second

        unbind_turn_route(token_first)  # stale token: the newer turn keeps its route
        assert route_for_task("chat-a") is second

        unbind_turn_route(token_second)
        assert route_for_task("chat-a") is None
        unbind_turn_route(token_second)  # double unbind is a no-op
        unbind_turn_route(None)

    def test_unbind_of_one_task_leaves_the_other_binding(self, clean_state):
        from tools.user_device.binding import bind_turn_route, route_for_task, unbind_turn_route

        route_a, route_b = _route("dev-a"), _route("dev-b")
        token_a = bind_turn_route("chat-a", route_a)
        token_b = bind_turn_route("chat-b", route_b)
        unbind_turn_route(token_a)
        assert route_for_task("chat-a") is None
        assert route_for_task("chat-b") is route_b
        unbind_turn_route(token_b)

    def test_env_route_is_keyed_by_the_device_env_key(self, clean_state):
        from tools.user_device.binding import (
            bind_turn_route, device_env_key, device_task_for, env_route_for_task, register_env_route,
            route_for_task,
        )

        route = _route("dev-1")
        bind_turn_route("chat-a", route)
        env_key = device_env_key(route, "chat-a")
        assert env_key == "user-device:dev-1:chat-a"
        register_env_route(env_key, route)
        assert env_route_for_task(env_key) is route
        assert env_route_for_task("chat-a") is None
        assert device_task_for(env_key) == env_key
        assert device_task_for("chat-a") is None

    def test_clear_task_env_overrides_drops_overrides_cwd_and_alias(self, clean_state):
        from tools import terminal_tool
        from tools import terminal_task_keys as keys

        terminal_tool.register_task_env_overrides("task-x", {"cwd": "/work/x"})
        # The alias table is keyed by the CHILD: cleanup drops the alias *of* the cleared task.
        keys.register_container_alias("task-x", "parent-y")
        assert keys.task_env_overrides(keys._qualify_task_key("task-x")) == {"cwd": "/work/x"}
        assert keys.get_session_cwd("task-x") == "/work/x"
        assert keys._resolve_container_alias("task-x") == "parent-y"

        terminal_tool.clear_task_env_overrides("task-x")
        assert keys.task_env_overrides(keys._qualify_task_key("task-x")) is None
        assert keys.get_session_cwd("task-x") is None
        assert keys._resolve_container_alias("task-x") == "task-x"


class TestDelegatedChildAliases:
    def test_delegated_child_inherits_its_parents_route_and_device_key(self, clean_state):
        from tools import terminal_task_keys as keys
        from tools.user_device.binding import (
            bind_turn_route, device_env_key, route_for_task, ssh_machine_env_key,
        )

        parent_route = _route("dev-1")
        bind_turn_route("parent-task", parent_route)
        keys.register_container_alias("child-task", "parent-task")
        keys.register_container_alias("grandchild-task", "child-task")

        assert route_for_task("child-task") is parent_route
        assert route_for_task("grandchild-task") is parent_route
        assert device_env_key(parent_route, "grandchild-task") == "user-device:dev-1:parent-task"
        assert ssh_machine_env_key("devbox", "child-task") == "ssh-machine:devbox:parent-task"
        # The root of the chain is the environment's own shell, so it is excluded.
        assert keys._shell_state_chain("grandchild-task") == ("grandchild-task", "child-task")

    def test_alias_chain_is_cycle_safe_and_ignores_an_empty_child(self, clean_state):
        from tools import terminal_task_keys as keys

        keys.register_container_alias("a", "b")
        keys.register_container_alias("b", "a")
        assert keys._resolve_container_alias("a") == "a"
        assert keys._shell_state_chain("a") == ("a", "b")
        keys.register_container_alias("", "ignored")
        assert keys._resolve_container_alias("") == ""

    def test_child_session_cwd_is_recorded_under_its_own_key(self, clean_state):
        from tools import terminal_task_keys as keys

        keys.register_container_alias("child-task", "parent-task")
        keys.record_session_cwd("parent-task", "/work/parent")
        keys.record_session_cwd("child-task", "/work/child")
        assert keys.get_session_cwd("child-task") == "/work/child"
        assert keys.get_session_cwd("parent-task") == "/work/parent"
        keys.clear_session_cwd("child-task")
        assert keys.get_session_cwd("child-task") is None
        assert keys.get_session_cwd("parent-task") == "/work/parent"


class TestProfileSeparation:
    def test_two_profiles_with_the_same_task_id_keep_separate_routes_and_cwds(self, clean_state, tmp_path):
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override
        from tools import terminal_task_keys as keys, terminal_tool
        from tools.user_device.binding import bind_turn_route, route_for_task

        homes = {name: tmp_path / "profiles" / name for name in ("research", "support")}
        for home in homes.values():
            home.mkdir(parents=True)
        route_a, route_b = _route("dev-a"), _route("dev-b")

        token = set_hermes_home_override(str(homes["research"]))
        try:
            bind_turn_route("shared-task-id", route_a)
            keys.record_session_cwd("shared-task-id", "/ws/research")
            terminal_tool.register_task_env_overrides("shared-task-id", {"cwd": "/ws/research"})
            key_a = keys._qualify_task_key("shared-task-id")
        finally:
            reset_hermes_home_override(token)

        token = set_hermes_home_override(str(homes["support"]))
        try:
            assert route_for_task("shared-task-id") is None
            assert keys.get_session_cwd("shared-task-id") is None
            assert terminal_tool.resolve_task_overrides("shared-task-id") == {}
            bind_turn_route("shared-task-id", route_b)
            keys.record_session_cwd("shared-task-id", "/ws/support")
            terminal_tool.register_task_env_overrides("shared-task-id", {"cwd": "/ws/support"})
            key_b = keys._qualify_task_key("shared-task-id")
        finally:
            reset_hermes_home_override(token)

        assert key_a != key_b
        token = set_hermes_home_override(str(homes["research"]))
        try:
            assert route_for_task("shared-task-id") is route_a
            assert keys.get_session_cwd("shared-task-id") == "/ws/research"
            assert terminal_tool.resolve_task_overrides("shared-task-id")["cwd"] == "/ws/research"
        finally:
            reset_hermes_home_override(token)


class TestReexportContract:
    def test_terminal_tool_reexports_the_same_objects_and_reads_through_accessors(self, monkeypatch):
        from tools import terminal_task_keys as keys, terminal_tool

        assert terminal_tool._session_cwd is keys._session_cwd
        assert terminal_tool._task_env_overrides is keys._task_env_overrides
        assert terminal_tool._container_aliases is keys._container_aliases
        assert terminal_tool._session_cwd_lock is keys._session_cwd_lock
        assert terminal_tool._container_alias_lock is keys._container_alias_lock
        assert terminal_tool._qualify_task_key is keys._qualify_task_key
        assert terminal_tool.register_container_alias is keys.register_container_alias

        # A swapped table must reach every reader, terminal_tool's own included.
        monkeypatch.setattr(keys, "_task_env_overrides", {})
        terminal_tool.register_task_env_overrides("swap-task", {"env_type": "local"})
        assert terminal_tool.resolve_task_overrides("swap-task") == {"env_type": "local"}
        assert terminal_tool._has_isolation_overrides("swap-task") is True
        terminal_tool.clear_task_env_overrides("swap-task")
        assert terminal_tool.resolve_task_overrides("swap-task") == {}


_ISOLATION_PROBE = r"""
import json, os, sys

import tui_gateway.server  # noqa: F401
import tui_gateway.ws  # noqa: F401

after_import = {
    "terminal_tool": "tools.terminal_tool" in sys.modules,
    "approval_gate": "approval.gate" in sys.modules,
    "approval_patterns": "approval.detection.patterns" in sys.modules,
    "task_keys": "tools.terminal_task_keys" in sys.modules,
    "binding": "tools.user_device.binding" in sys.modules,
}
from tools.user_device.binding import route_for_task

route = route_for_task("unbound-synthetic-task-181130")

from tools import terminal_tool

call = json.loads(terminal_tool.terminal_tool(command="echo startup-probe", task_id="startup-probe"))
after_call = {
    "terminal_tool": "tools.terminal_tool" in sys.modules,
    "approval_patterns": "approval.detection.patterns" in sys.modules,
    "exit_code": call.get("exit_code"),
    "output": (call.get("output") or "").strip(),
}
# The gateway import redirects sys.stdout, so the verdict goes to a file the parent reads.
payload = {"after_import": after_import, "route_is_none": route is None, "after_call": after_call}
with open(os.environ["ISOLATION_OUT"], "w", encoding="utf-8") as handle:
    handle.write(json.dumps(payload, sort_keys=True))
"""


class TestGatewayStartupImportIsolation:
    def test_tui_gateway_import_does_not_load_the_terminal_tool(self, tmp_path):
        """Importing tui_gateway must not reach tools.terminal_tool / approval detection (#181130).

        A real terminal call afterwards still loads both — the laziness is only about the import.
        """
        repo = str(Path(__file__).resolve().parents[2])
        home = tmp_path / "fresh-home"
        home.mkdir()
        out_file = tmp_path / "isolation.json"
        env = dict(os.environ)
        env.update({
            "HERMES_HOME": str(home),
            "PYTHONPATH": repo,
            "PYTHONDONTWRITEBYTECODE": "1",
            "HERMES_DISABLE_LAZY_INSTALLS": "1",
            "TERMINAL_ENV": "local",
            "ISOLATION_OUT": str(out_file),
        })
        proc = subprocess.run(
            [sys.executable, "-c", _ISOLATION_PROBE], cwd=repo, env=env,
            capture_output=True, text=True, timeout=280, check=False,
        )
        assert proc.returncode == 0 and out_file.exists(), proc.stdout[-2000:] + proc.stderr[-4000:]
        result = json.loads(out_file.read_text(encoding="utf-8"))

        after_import = result["after_import"]
        assert after_import["terminal_tool"] is False
        assert after_import["approval_gate"] is False
        assert after_import["approval_patterns"] is False
        assert after_import["task_keys"] is True
        assert after_import["binding"] is True
        assert result["route_is_none"] is True

        after_call = result["after_call"]
        assert after_call["terminal_tool"] is True
        assert after_call["approval_patterns"] is True
        assert after_call["exit_code"] == 0 and "startup-probe" in after_call["output"]
