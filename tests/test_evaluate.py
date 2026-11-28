from rsi_loop.evaluate import BlindSet, CodeItem, MathItem, grade, load_blind_set


class _Script:
    def __init__(self, math_text: str, code_text: str) -> None:
        self.math_text = math_text
        self.code_text = code_text

    def generate(self, prompt, *, n, temperature, max_new_tokens, seed, kind):
        del prompt, n, temperature, max_new_tokens, seed
        if kind == "eval_math":
            return [self.math_text]
        if kind == "eval_code":
            return [self.code_text]
        raise AssertionError(kind)


def _blind() -> BlindSet:
    return BlindSet(
        math=[MathItem(id="m", question="What is 2 + 2?", answer="4")],
        code=[
            CodeItem(
                id="c",
                prompt="Write def inc(n): that adds one.",
                entry="inc",
                tests=["assert inc(1) == 2", "assert inc(0) == 1"],
            )
        ],
    )


def test_grade_counts_exact_math_and_hidden_tests():
    perfect = _Script("FINAL: 4", "def inc(n):\n    return n + 1\n")
    score = grade(perfect, _blind(), max_new_tokens=32, seed=0, sandbox_timeout_s=3, sandbox_memory_mb=512)
    assert score.math_correct == 1
    assert score.code_correct == 1
    assert score.combined_accuracy == 1.0

    wrong = _Script("FINAL: 0", "def inc(n):\n    return 0\n")
    missed = grade(wrong, _blind(), max_new_tokens=32, seed=0, sandbox_timeout_s=3, sandbox_memory_mb=512)
    assert missed.math_correct == 0
    assert missed.code_correct == 0


def test_builtin_blind_set_loads():
    blind = load_blind_set("builtin")
    assert len(blind.math) == 4
    assert len(blind.code) == 2
    assert blind.math[0].answer == "13"
    assert "twice" == blind.code[0].entry
