from eval.judge import parse_scores
from eval.metrics import hit_at_k, keyword_coverage, mrr, rank_of, unique_docs


def test_unique_docs_keeps_first_appearance():
    assert unique_docs(["a", "b", "a", "c", "b"]) == ["a", "b", "c"]


def test_rank_of_collapses_duplicate_chunks():
    # chunks: a, a, b -> documents: a, b, so b has rank 2 (not 3)
    assert rank_of("b", ["a", "a", "b"]) == 2
    assert rank_of("z", ["a", "b"]) is None


def test_hit_at_k_and_mrr_hand_computed():
    ranks = [1, 2, 4, None]
    assert hit_at_k(ranks, 1) == 0.25
    assert hit_at_k(ranks, 3) == 0.5
    assert hit_at_k(ranks, 5) == 0.75
    assert mrr(ranks) == (1 + 0.5 + 0.25 + 0) / 4


def test_empty_inputs():
    assert hit_at_k([], 3) == 0.0
    assert mrr([]) == 0.0


def test_keyword_coverage():
    assert keyword_coverage("Stone, NAVY and olive", ["stone", "navy", "black"]) == 2 / 3
    assert keyword_coverage("anything", []) == 0.0


def test_parse_scores():
    ok = parse_scores('Sure! {"correctness": 4, "faithfulness": 5, "reason": "fine"}')
    assert ok == {"correctness": 4, "faithfulness": 5, "reason": "fine"}
    assert parse_scores("not json") is None
    assert parse_scores('{"correctness": "x"}') is None
