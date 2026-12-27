"""Tests of crap.py, the `make crap` orchestration: `uvx pytest tools/crap`. The llvm, cmake and lizard steps are not run."""

import pytest

import crap


def test_run_returns_stdout_and_exits_with_both_streams_on_failure():
    assert crap.run(["printf", "ok"]) == "ok"
    assert crap.run(["true"], quiet=False) is None
    with pytest.raises(SystemExit) as failure:
        crap.run(["sh", "-c", "echo out; echo err >&2; exit 3"])
    assert str(failure.value) == "command failed: sh -c echo out; echo err >&2; exit 3\nout\nerr\n"


def test_run_stops_a_hung_command_and_prints_what_it_printed():
    # A test that hangs: the output so far names it, and must reach the log instead of being lost when the CI job is
    # cancelled at its own limit.
    # The file name is printed as test/sql/$name.test, so it is in the output and not in the command line.
    with pytest.raises(SystemExit) as hung:
        crap.run(["sh", "-c", "name=hangs; echo test/sql/$name.test; sleep 30"], timeout=1)
    command = "sh -c name=hangs; echo test/sql/$name.test; sleep 30"
    assert str(hung.value) == f"command timed out after 1 s: {command}\ntest/sql/hangs.test\n"


def test_text_of_a_timed_out_stream():
    assert crap.text(None) == ""
    assert crap.text(b"out\xff") == "out\ufffd"
    assert crap.text("out") == "out"


def test_lizard_is_found_on_path_or_run_through_uvx(monkeypatch):
    monkeypatch.setattr(crap.shutil, "which", lambda name: "/opt/bin/lizard")
    assert crap.lizard() == ["/opt/bin/lizard"]
    monkeypatch.setattr(crap.shutil, "which", lambda name: None)
    assert crap.lizard() == ["uvx", "--quiet", "lizard"]


def test_tool_uses_xcrun_on_macos_only(monkeypatch):
    monkeypatch.setattr(crap.platform, "system", lambda: "Darwin")
    assert crap.tool("llvm-cov") == ["xcrun", "llvm-cov"]
    monkeypatch.setattr(crap.platform, "system", lambda: "Linux")
    monkeypatch.setattr(crap.shutil, "which", lambda name: None)
    assert crap.tool("llvm-cov") == ["llvm-cov"]
