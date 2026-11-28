import os

from rsi_loop.sandbox import run_python


def test_passing_program():
    result = run_python("answer = 6 + 7\nassert answer == 13\nprint('ok')\n", timeout_s=3)
    assert result.ok
    assert "ok" in result.stdout
    assert not result.timed_out


def test_failing_assert_is_not_ok():
    result = run_python("assert 1 == 2\n", timeout_s=3)
    assert not result.ok
    assert not result.timed_out


def test_timeout_stops_an_infinite_loop():
    result = run_python("while True:\n    pass\n", timeout_s=1.5, memory_mb=512)
    assert not result.ok
    assert result.timed_out


def test_socket_import_is_blocked():
    result = run_python("import socket\nsocket.socket()\n", timeout_s=3)
    assert not result.ok
    assert "blocked" in result.stderr.lower()


def test_importlib_cannot_load_socket():
    source = "import importlib\nimportlib.import_module('socket')\n"
    result = run_python(source, timeout_s=3)
    assert not result.ok


def test_os_system_is_blocked():
    result = run_python("import os\nos.system('echo should-not-run')\n", timeout_s=3)
    assert not result.ok
    assert "blocked" in result.stderr.lower()


def test_parent_environment_is_not_visible():
    os.environ["RSI_SECRET"] = "hunter2"
    try:
        result = run_python(
            "import os\nprint(os.environ.get('RSI_SECRET', 'MISSING'))\n",
            timeout_s=3,
        )
    finally:
        del os.environ["RSI_SECRET"]
    assert result.ok
    assert "hunter2" not in result.stdout
    assert "MISSING" in result.stdout
