from rsi_loop.prompts import implement, write_tests
from rsi_loop.verify_code import select_solutions


def test_solution_prompt_does_not_contain_the_tests():
    prompt = implement("twice", "def twice(n):", "Double the integer argument.")
    assert "assert " not in prompt
    tests = write_tests("twice", "def twice(n):", "Double the integer argument.")
    assert "def twice(n):" in tests
    assert "return n" not in tests
    assert "Do not define the function" in tests


def test_passing_solution_is_kept_and_stub_is_not():
    tests = "assert add_one(1) == 2\nassert add_one(4) == 5\n"
    good = "def add_one(n):\n    return n + 1\n"
    bad = "def add_one(n):\n    return 0\n"
    asserts, passing = select_solutions(
        "add_one",
        "def add_one(n):",
        tests,
        [bad, good, good],
        timeout_s=3,
        memory_mb=512,
        limit=2,
    )
    assert asserts == ["assert add_one(1) == 2", "assert add_one(4) == 5"]
    assert passing == ["def add_one(n):\n    return n + 1\n"]


def test_vacuous_tests_are_rejected():
    tests = "assert maybe(1) is None\nassert maybe(2) is None\n"
    body = "def maybe(n):\n    return 1\n"
    asserts, passing = select_solutions(
        "maybe",
        "def maybe(n):",
        tests,
        [body],
        timeout_s=3,
        memory_mb=512,
        limit=2,
    )
    assert asserts == []
    assert passing == []


def test_unsafe_assert_lines_are_dropped():
    tests = "assert add(1, 1) == 2; import os\nassert add(0, 0) == 0\n"
    asserts, passing = select_solutions(
        "add",
        "def add(a, b):",
        tests,
        ["def add(a, b):\n    return a + b\n"],
        timeout_s=3,
        memory_mb=512,
        limit=1,
    )
    assert asserts == []
    assert passing == []
