from rsi_loop.filter import Example, SeenStore, fingerprint


def _example(problem: str, completion: str) -> Example:
    return Example(
        domain="math",
        problem=problem,
        prompt="solve",
        completion=completion,
        consensus="1",
    )


def test_filter_drops_duplicates_blind_items_and_repeats():
    store = SeenStore(["What is 6 + 7?"])
    assert store.blocked_problem("What is 6 + 7?")
    assert store.blocked_problem("  what   is 6 + 7? ")
    first = store.filter_new(
        [
            _example("What is 3 + 4?", "FINAL: 7"),
            _example("What is 3 + 4?", "FINAL: 7"),
            _example("What is 3 + 4?", "3 + 4 = 7\nFINAL: 7"),
            _example("What is 6 + 7?", "FINAL: 13"),
        ]
    )
    assert [item.completion for item in first] == ["FINAL: 7", "3 + 4 = 7\nFINAL: 7"]
    second = store.filter_new([_example("What is 3 + 4?", "another writeup\nFINAL: 7")])
    assert second == []


def test_attempted_problems_are_not_proposed_again():
    store = SeenStore()
    store.remember("What is 9 + 9?")
    assert store.blocked_problem("What is 9 + 9?")
    assert fingerprint("What is 9 + 9?") in store.attempted
