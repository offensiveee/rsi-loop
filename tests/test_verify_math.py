from rsi_loop.parsing import extract_answer, normalize_number, parse_code_proposal, parse_math_problem
from rsi_loop.verify_math import agreeing_completions, majority_answer


def test_normalize_number_equates_surface_forms():
    assert normalize_number("04") == "4"
    assert normalize_number("+4") == "4"
    assert normalize_number("4.0") == "4"
    assert normalize_number("-3.50") == "-3.5"


def test_extract_prefers_the_last_explicit_final_line():
    text = "The example says FINAL: 2\nThen the calculation gives 9.\nFINAL: 9\n"
    assert extract_answer(text) == "9"


def test_extract_falls_back_to_the_last_number():
    assert extract_answer("I think the total is 15.") == "15"


def test_majority_requires_a_unique_winner():
    samples = ["FINAL: 4", "FINAL: 4", "FINAL: 5", "FINAL: 5"]
    assert majority_answer(samples, min_votes=2) is None


def test_majority_rejects_a_thin_lead():
    samples = ["FINAL: 4", "FINAL: 5", "FINAL: 6"]
    assert majority_answer(samples, min_votes=2) is None


def test_parse_math_problem_accepts_a_bare_question():
    assert parse_math_problem("What is 5 times 4?") == "What is 5 times 4?"
    labeled = "Sure.\nPROBLEM: What is 2 plus 2?\nThe answer is 4."
    assert parse_math_problem(labeled) == "What is 2 plus 2?"
    assert parse_math_problem("PROBLEM: <question>") is None


def test_parse_code_proposal_ignores_trailing_prose():
    text = (
        "NAME: min_value\n"
        "SPEC: Finds the minimum value among a list of numbers.\n"
        "SIGNATURE: def min_value(values):\n"
        "This function returns the smallest number.\n"
    )
    assert parse_code_proposal(text) == (
        "min_value",
        "Finds the minimum value among a list of numbers.",
        "def min_value(values):",
    )


def test_majority_accepts_agreement_and_keeps_distinct_writeups():
    samples = [
        "3 + 1 = 4\nFINAL: 4",
        "FINAL: 4",
        "FINAL: 4",
        "FINAL: 9",
    ]
    assert majority_answer(samples, min_votes=2) == "4"
    kept = agreeing_completions(samples, "4", limit=2)
    assert kept == ["3 + 1 = 4\nFINAL: 4", "FINAL: 4"]
