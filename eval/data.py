"""Evaluation data: SQuAD v1.1 validation set turned into a document collection with gold answer positions.

Each Wikipedia article becomes one document (its paragraphs joined), so chunking really matters. For every question
we know the character position of the answer in the article, hence which chunk(s) a retriever must return.
A few articles are held out of the index: their questions are "not in the documents" and test abstention."""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "squad_validation.parquet"


@dataclass
class Question:
    qid: str
    doc_id: str
    question: str
    answers: list[str]
    answer_pos: int          # character offset of the first gold answer in the article text
    answerable: bool = True


def _download() -> "pandas.DataFrame":  # noqa: F821
    import pandas as pd
    if not CACHE.exists():
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        try:
            from huggingface_hub import hf_hub_download
            p = hf_hub_download("rajpurkar/squad", "plain_text/validation-00000-of-00001.parquet", repo_type="dataset")
            Path(CACHE).write_bytes(Path(p).read_bytes())
        except Exception as e:  # fall back to the datasets library
            print(f"hf_hub_download failed ({e}); trying datasets.load_dataset")
            from datasets import load_dataset
            load_dataset("rajpurkar/squad", split="validation").to_parquet(str(CACHE))
    return pd.read_parquet(CACHE)


def load_squad(n_holdout_articles: int = 4, seed: int = 0) -> tuple[dict[str, str], list[Question]]:
    df = _download()
    docs, offsets = {}, {}
    for title, g in df.groupby("title", sort=False):
        paras = list(dict.fromkeys(g["context"]))
        text, pos = "", {}
        for p in paras:
            pos[p] = len(text)
            text += p + "\n\n"
        docs[title] = text.rstrip()
        offsets[title] = pos
    titles = sorted(docs)
    held = set(random.Random(seed).sample(titles, n_holdout_articles))
    qs = []
    for r in df.itertuples():
        ans = list(r.answers["text"])
        start = int(r.answers["answer_start"][0])
        qs.append(Question(r.id, r.title, r.question, ans, offsets[r.title][r.context] + start, r.title not in held))
    indexed = {t: d for t, d in docs.items() if t not in held}
    return indexed, qs


def synthetic(n_docs: int = 12, q_per_doc: int = 8, seed: int = 0) -> tuple[dict[str, str], list[Question]]:
    """Small SQuAD-shaped dataset for offline smoke tests (no download)."""
    rng = random.Random(seed)
    words = "river city castle engine protein galaxy theorem harbour violin glacier algorithm senate".split()
    docs, qs = {}, []
    for d in range(n_docs + 2):
        title = f"Article_{d}"
        text = ""
        for p in range(q_per_doc):
            subj = f"{rng.choice(words)}{d}x{p}"
            year = str(1800 + rng.randrange(200))
            filler = " ".join(rng.choice(words) for _ in range(60))
            sent = f"The {subj} was completed in {year}. "
            if d < n_docs:
                qs.append(Question(f"{d}-{p}", title, f"When was the {subj} completed?", [year],
                                   len(text) + len(filler) + 2 + sent.index(year)))
            else:
                qs.append(Question(f"{d}-{p}", title, f"When was the {subj} completed?", [year], -1, False))
            text += filler + ". " + sent + filler + ".\n\n"
        if d < n_docs:
            docs[title] = text.rstrip()
    return docs, qs


def sample(qs: list[Question], n_answerable: int, n_unanswerable: int, seed: int = 0) -> list[Question]:
    rng = random.Random(seed)
    a = [q for q in qs if q.answerable]
    u = [q for q in qs if not q.answerable]
    return rng.sample(a, min(n_answerable, len(a))) + rng.sample(u, min(n_unanswerable, len(u)))


def calibration_split(qs: list[Question], used: list[Question]) -> tuple[list[Question], list[Question]]:
    """Answerable and unanswerable questions that are not in `used`."""
    taken = {q.qid for q in used}
    free = [q for q in qs if q.qid not in taken]
    return [q for q in free if q.answerable], [q for q in free if not q.answerable]


def save_questions(qs: list[Question], path: Path) -> None:
    path.write_text("\n".join(json.dumps(asdict(q)) for q in qs))
