from rsi_loop.evaluate import (
    BlindSet,
    CodeItem,
    MathItem,
    grade,
    gsm8k_answer,
    humaneval_to_item,
    load_blind_set,
    mbpp_to_item,
    safe_preamble,
)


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


def test_safe_preamble_keeps_typing_and_drops_os():
    prompt = "from typing import List\nimport os\nimport math\n"
    kept = safe_preamble(prompt)
    assert "typing" in kept
    assert "math" in kept
    assert "os" not in kept


def test_gsm8k_answer_strips_the_working():
    text = "Natalia sold 48/2 = 24 clips.\n#### 24"
    assert gsm8k_answer(text) == "24"
    assert gsm8k_answer("#### 1,024") == "1024"


def test_humaneval_body_is_stitched_and_checked():
    item = humaneval_to_item(
        {
            "task_id": "HumanEval/0",
            "entry_point": "add",
            "prompt": 'def add(a, b):\n    """Add two numbers."""\n',
            "test": "def check(candidate):\n    assert candidate(1, 2) == 3\n    assert candidate(0, 0) == 0\n",
        },
        0,
    )
    blind = BlindSet(code=[item], source="unit")

    class _Body:
        def generate(self, prompt, *, n, temperature, max_new_tokens, seed, kind):
            del prompt, n, temperature, max_new_tokens, seed, kind
            return ["    return a + b\n"]

    score = grade(_Body(), blind, max_new_tokens=16, seed=0, sandbox_timeout_s=3, sandbox_memory_mb=512)
    assert score.code_correct == 1


def test_mbpp_item_hides_the_solution_body():
    item = mbpp_to_item(
        {
            "task_id": 11,
            "prompt": "Return the sum of two numbers.",
            "code": "def add(a, b):\n    return a + b\n",
            "test_list": ["assert add(1, 2) == 3", "assert add(0, 0) == 0"],
        },
        0,
    )
    assert item.entry == "add"
    assert "return a + b" not in item.prompt
    assert "assert add(1, 2) == 3" in item.harness


def test_mix_falls_back_offline(monkeypatch):
    def boom(limit):
        raise RuntimeError("hub down")

    monkeypatch.setattr("rsi_loop.evaluate._load_gsm8k", boom)
    monkeypatch.setattr("rsi_loop.evaluate._load_humaneval", boom)
    blind = load_blind_set("mix:gsm8k=2,humaneval=1")
    assert blind.fallback
    assert len(blind.math) == 2
    assert len(blind.code) == 1
    assert blind.math[0].id.startswith("hard-")


def test_hard_offline_reference_solutions_pass():
    blind = load_blind_set("hard")
    answers = {
        "hard-clamp": "def clamp(x, lo, hi):\n    return max(lo, min(hi, x))\n",
        "hard-evens": "def sum_evens(nums):\n    return sum(x for x in nums if x % 2 == 0)\n",
        "hard-vowels": "def count_vowels(text):\n    return sum(ch.lower() in 'aeiou' for ch in text)\n",
        "hard-middle": "def middle(a, b, c):\n    return sorted((a, b, c))[1]\n",
    }

    class _Ref:
        def generate(self, prompt, *, n, temperature, max_new_tokens, seed, kind):
            del n, temperature, max_new_tokens, seed
            if kind == "eval_math":
                for item in blind.math:
                    if item.question in prompt:
                        return [f"FINAL: {item.answer}"]
                return ["FINAL: 0"]
            for item in blind.code:
                if item.entry in prompt:
                    return [answers[item.id]]
            raise AssertionError(prompt)

    score = grade(_Ref(), blind, max_new_tokens=32, seed=0, sandbox_timeout_s=3, sandbox_memory_mb=512)
    assert score.math_correct == score.math_total == 8
    assert score.code_correct == score.code_total == 4
