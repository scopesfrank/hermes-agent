"""Behavior contracts for the patch tool's multi-edit shape (#518): several find-and-replace
edits to one file in one call, applied in order, all-or-nothing."""

import json

from tools.builtin.files.operations import ShellFileOperations, apply_edit_sequence
from tools.builtin.files.tool import PATCH_SCHEMA, patch_tool
from tools.builtin.files.v4a import PatchShape, patch_shape


def _j(raw: str) -> dict:
    return json.loads(raw)


def _bind_local(monkeypatch, tmp_path):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))


def test_multi_edit_applies_edits_in_sequence(tmp_path, monkeypatch):
    _bind_local(monkeypatch, tmp_path)
    target = tmp_path / "mod.py"
    target.write_text("def foo():\n    return None\n", encoding="utf-8")

    writes = []
    original_write = ShellFileOperations.write_file

    def spy(self, path, content, pre_content=None):
        writes.append((path, content))
        return original_write(self, path, content, pre_content=pre_content)

    monkeypatch.setattr(ShellFileOperations, "write_file", spy)

    result = _j(patch_tool(path=str(target), task_id="multi", edits=[
        {"old_string": "def foo():", "new_string": "def foo(x):"},
        # Only matches the content the first edit left.
        {"old_string": "def foo(x):\n    return None", "new_string": "def foo(x):\n    return x"},
    ]))

    assert not result.get("error"), result
    assert result.get("success") is True
    assert target.read_text(encoding="utf-8") == "def foo(x):\n    return x\n"
    assert result.get("diff")
    assert result.get("files_modified")
    assert len(writes) == 1  # one write for the whole batch


def test_multi_edit_failing_edit_leaves_file_unchanged(tmp_path, monkeypatch):
    _bind_local(monkeypatch, tmp_path)
    target = tmp_path / "mod.py"
    original = b"def foo():\n    return None\n"
    target.write_bytes(original)

    result = _j(patch_tool(path=str(target), task_id="multi", edits=[
        {"old_string": "def foo():", "new_string": "def foo(x):"},
        {"old_string": "text that is nowhere in the file", "new_string": "whatever"},
    ]))

    assert result.get("error")
    assert "edit 2 of 2" in result["error"]
    assert not result.get("success")
    assert target.read_bytes() == original


def test_multi_edit_shape_and_schema():
    edits = [{"old_string": "x", "new_string": "y"}]
    assert patch_shape({"path": "a", "edits": edits}) is PatchShape.MULTI_EDIT
    assert patch_shape({"path": "a", "edits": edits, "patch": "*** Begin Patch\n*** End Patch"}) is None
    assert patch_shape({"path": "a", "edits": edits, "patch": "*** Begin Patch\n*** End Patch",
                        "mode": "multi_edit"}) is PatchShape.MULTI_EDIT
    assert patch_shape({"path": "a", "edits": []}) is PatchShape.REPLACE

    params = PATCH_SCHEMA["parameters"]
    assert params["properties"]["edits"]["type"] == "array"
    assert params["properties"]["edits"]["items"]["required"] == ["old_string", "new_string"]
    assert params["required"] == ["path"]


def test_multi_edit_rejects_malformed_and_replace_all(tmp_path, monkeypatch):
    _bind_local(monkeypatch, tmp_path)
    target = tmp_path / "dup.txt"
    target.write_text("a = 1\nb = 1\n", encoding="utf-8")

    replaced = _j(patch_tool(path=str(target), task_id="multi",
                             edits=[{"old_string": "1", "new_string": "2", "replace_all": True}]))
    assert not replaced.get("error"), replaced
    assert target.read_text(encoding="utf-8") == "a = 2\nb = 2\n"

    missing_new = _j(patch_tool(path=str(target), task_id="multi", edits=[{"old_string": "a = 2"}]))
    assert missing_new.get("error") and "edit 1 of" in missing_new["error"]

    not_an_object = _j(patch_tool(path=str(target), task_id="multi", edits=["not an edit"]))
    assert not_an_object.get("error") and "edit 1 of" in not_an_object["error"]

    # A non-list `edits` is not a multi-edit call; the batch helper refuses it outright.
    _content, _note, error = apply_edit_sequence("a = 2\n", "x", str(target))
    assert error and "edits must be a non-empty list" in error
