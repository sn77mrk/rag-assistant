from app.ingest.chunker import Chunk
from app.retrieval.index import Hit
from eval import metrics as M
from eval.data import calibration_split, sample, synthetic


def test_normalisation_f1_and_containment():
    assert M.normalize("The  Eiffel Tower!") == "eiffel tower"
    assert M.token_f1("in 1889 the tower", "1889") == 0.5
    assert M.contains_answer("It opened in 1889 [1].", ["1889"]) and not M.contains_answer("18890", ["1889"])


def test_gold_rank_recall_mrr_auc():
    hits = [Hit(Chunk("a", 0, "x", 0, 100), 1.0), Hit(Chunk("b", 0, "y", 0, 100), 0.5), Hit(Chunk("b", 1, "z", 90, 200), 0.4)]
    assert M.gold_rank(hits, "b", 95) == 2 and M.gold_rank(hits, "b", 150) == 3 and M.gold_rank(hits, "c", 5) is None
    ranks = [1, 3, None, 2]
    assert M.recall_at(ranks, 1) == 0.25 and M.recall_at(ranks, 3) == 0.75
    assert abs(M.mrr(ranks) - (1 + 1 / 3 + 0 + 0.5) / 4) < 1e-9
    assert M.roc_auc([2, 3], [1, 0]) == 1.0 and M.roc_auc([1], [1]) == 0.5


def test_synthetic_gold_positions_point_at_answers():
    docs, qs = synthetic()
    for q in qs:
        if q.answerable:
            assert docs[q.doc_id][q.answer_pos:q.answer_pos + 4] == q.answers[0]
    assert any(not q.answerable for q in qs)


def test_calibration_never_sees_evaluation_questions():
    _, qs = synthetic()
    used = sample(qs, 30, 10, seed=3)
    pos, neg = calibration_split(qs, used)
    assert pos and neg and not {q.qid for q in pos + neg} & {q.qid for q in used}
    assert all(q.answerable for q in pos) and not any(q.answerable for q in neg)
