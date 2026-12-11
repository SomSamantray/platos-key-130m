"""Curated subject-disjoint factual Q&A, dark-memory, and summarization dataset engine."""

from __future__ import annotations

import json
import random
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from platos_key.config import MAX_CALIBRATION_EXAMPLES

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


@dataclass(frozen=True)
class RelationTemplate:
    """Prompt templates for direct recall, paraphrased recall, and 3-shot probing."""

    relation: str
    direct_prefix: str
    direct_suffix: str
    paraphrase_prefix: str
    paraphrase_suffix: str

    def format_direct(self, subject: str) -> str:
        return f"{self.direct_prefix}{subject}{self.direct_suffix}"

    def format_direct_prefix_through_subject(self, subject: str) -> str:
        return f"{self.direct_prefix}{subject}"

    def format_paraphrase(self, subject: str) -> str:
        return f"{self.paraphrase_prefix}{subject}{self.paraphrase_suffix}"


RELATION_TEMPLATES: dict[str, RelationTemplate] = {
    "capital": RelationTemplate(
        relation="capital",
        direct_prefix="The capital of ",
        direct_suffix=" is",
        paraphrase_prefix="The national capital city of ",
        paraphrase_suffix=" is",
    ),
    "continent": RelationTemplate(
        relation="continent",
        direct_prefix="The country ",
        direct_suffix=" is located in the continent of",
        paraphrase_prefix="Geographically, ",
        paraphrase_suffix=" lies on the continent of",
    ),
    "language": RelationTemplate(
        relation="language",
        direct_prefix="The primary official language of ",
        direct_suffix=" is",
        paraphrase_prefix="People in ",
        paraphrase_suffix=" primarily speak",
    ),
    "currency": RelationTemplate(
        relation="currency",
        direct_prefix="The official currency of ",
        direct_suffix=" is the",
        paraphrase_prefix="The monetary unit used in ",
        paraphrase_suffix=" is the",
    ),
    "element_symbol": RelationTemplate(
        relation="element_symbol",
        direct_prefix="The chemical symbol for ",
        direct_suffix=" is",
        paraphrase_prefix="On the periodic table, ",
        paraphrase_suffix=" has the symbol",
    ),
    "author": RelationTemplate(
        relation="author",
        direct_prefix="The book ",
        direct_suffix=" was written by",
        paraphrase_prefix="The author of ",
        paraphrase_suffix=" is",
    ),
    "director": RelationTemplate(
        relation="director",
        direct_prefix="The film ",
        direct_suffix=" was directed by",
        paraphrase_prefix="The director of the movie ",
        paraphrase_suffix=" is",
    ),
    "landmark_country": RelationTemplate(
        relation="landmark_country",
        direct_prefix="The famous landmark ",
        direct_suffix=" is located in",
        paraphrase_prefix="Tourists visit ",
        paraphrase_suffix=" in the country of",
    ),
    "inventor": RelationTemplate(
        relation="inventor",
        direct_prefix="The creator associated with ",
        direct_suffix=" is",
        paraphrase_prefix="History credits the invention of ",
        paraphrase_suffix=" to",
    ),
    "company_hq": RelationTemplate(
        relation="company_hq",
        direct_prefix="The company ",
        direct_suffix=" is headquartered in",
        paraphrase_prefix="The global headquarters of ",
        paraphrase_suffix=" is located in",
    ),
    "scientist_field": RelationTemplate(
        relation="scientist_field",
        direct_prefix="The renowned scientist ",
        direct_suffix=" is best known for work in",
        paraphrase_prefix="The primary scientific discipline of ",
        paraphrase_suffix=" was",
    ),
    "composer_era": RelationTemplate(
        relation="composer_era",
        direct_prefix="The classical composer ",
        direct_suffix=" belonged to the",
        paraphrase_prefix="In music history, ",
        paraphrase_suffix=" was a composer of the",
    ),
}


@dataclass(frozen=True)
class FactRecord:
    """Single factual (subject, relation, answer) entry."""

    fact_id: str
    subject: str
    relation: str
    answer: str
    aliases: tuple[str, ...] = ()

    @property
    def template(self) -> RelationTemplate:
        return RELATION_TEMPLATES[self.relation]

    def direct_prompt(self) -> str:
        return self.template.format_direct(self.subject)

    def prefix_through_subject(self) -> str:
        return self.template.format_direct_prefix_through_subject(self.subject)

    def paraphrase_prompt(self) -> str:
        return self.template.format_paraphrase(self.subject)

    def accepted_answers(self) -> tuple[str, ...]:
        return (self.answer, *self.aliases)


@dataclass(frozen=True)
class SummaryRecord:
    """Short-to-medium text summarization benchmark item."""

    doc_id: str
    split: str
    domain: str
    passage: str
    reference_summary: str


@dataclass(frozen=True)
class FactSplits:
    """Subject-disjoint splits for calibration, validation, and held-out indexed eval."""

    calibration: tuple[FactRecord, ...]
    validation: tuple[FactRecord, ...]
    held_out_indexed: tuple[FactRecord, ...]

    def all_facts(self) -> tuple[FactRecord, ...]:
        return (*self.calibration, *self.validation, *self.held_out_indexed)


def load_facts(path: Path | None = None) -> list[FactRecord]:
    """Load factual triples from JSON."""
    src = path or (DATA_DIR / "facts.json")
    raw = json.loads(src.read_text(encoding="utf-8"))
    facts: list[FactRecord] = []
    for idx, item in enumerate(raw):
        rel = item["relation"]
        if rel not in RELATION_TEMPLATES:
            raise ValueError(f"Unknown relation {rel!r} at index {idx}")
        facts.append(
            FactRecord(
                fact_id=item.get("fact_id", f"f{idx:04d}"),
                subject=item["subject"],
                relation=rel,
                answer=item["answer"],
                aliases=tuple(item.get("aliases", ())),
            )
        )
    return facts


def load_summaries(path: Path | None = None) -> list[SummaryRecord]:
    """Load summarization benchmark items from JSON."""
    src = path or (DATA_DIR / "summaries.json")
    raw = json.loads(src.read_text(encoding="utf-8"))
    return [
        SummaryRecord(
            doc_id=item["doc_id"],
            split=item["split"],
            domain=item["domain"],
            passage=item["passage"],
            reference_summary=item["reference_summary"],
        )
        for item in raw
    ]


def split_facts_by_subject(
    facts: Iterable[FactRecord],
    cal_ratio: float = 0.60,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> FactSplits:
    """Deterministically partition facts by unique normalized subject with zero leakage."""
    by_subject: dict[str, list[FactRecord]] = {}
    for fact in facts:
        key = fact.subject.strip().lower()
        by_subject.setdefault(key, []).append(fact)

    subjects = sorted(by_subject.keys())
    rng = random.Random(seed)
    rng.shuffle(subjects)

    n = len(subjects)
    n_cal = max(1, round(n * cal_ratio))
    n_val = max(1, round(n * val_ratio))
    if n_cal + n_val >= n:
        n_cal = max(1, n - 2)
        n_val = 1

    cal_subjects = subjects[:n_cal]
    val_subjects = subjects[n_cal : n_cal + n_val]
    held_subjects = subjects[n_cal + n_val :]

    calibration = tuple(f for s in cal_subjects for f in by_subject[s])
    validation = tuple(f for s in val_subjects for f in by_subject[s])
    held_out = tuple(f for s in held_subjects for f in by_subject[s])

    splits = FactSplits(
        calibration=calibration,
        validation=validation,
        held_out_indexed=held_out,
    )
    assert_disjoint_splits(splits)
    return splits


def assert_disjoint_splits(
    splits: FactSplits,
    max_calibration: int = MAX_CALIBRATION_EXAMPLES,
) -> None:
    """Verify strict zero subject overlap across splits and R3 calibration size cap."""
    cal_s = {f.subject.strip().lower() for f in splits.calibration}
    val_s = {f.subject.strip().lower() for f in splits.validation}
    held_s = {f.subject.strip().lower() for f in splits.held_out_indexed}

    if cal_s & val_s:
        raise AssertionError(f"Calibration/validation subject overlap: {cal_s & val_s}")
    if cal_s & held_s:
        raise AssertionError(f"Calibration/held-out subject overlap: {cal_s & held_s}")
    if val_s & held_s:
        raise AssertionError(f"Validation/held-out subject overlap: {val_s & held_s}")
    if len(splits.calibration) >= max_calibration:
        raise AssertionError(
            f"Calibration split ({len(splits.calibration)}) must be strictly < {max_calibration}"
        )


def assert_disjoint_summaries(records: Iterable[SummaryRecord]) -> None:
    """Verify calibration and held-out summarization passages do not overlap."""
    cal_docs = {r.passage.strip().lower() for r in records if r.split == "calibration"}
    held_docs = {r.passage.strip().lower() for r in records if r.split == "held_out"}
    if cal_docs & held_docs:
        raise AssertionError("Overlap detected between calibration and held-out summary passages")


def build_three_shot_prompt(
    target: FactRecord,
    exemplar_pool: Iterable[FactRecord],
    k: int = 3,
) -> str:
    """Construct a k-shot in-context prompt using same-relation, distinct-answer exemplars."""
    target_subj = target.subject.strip().lower()
    target_ans = target.answer.strip().lower()
    same_rel = [
        f
        for f in exemplar_pool
        if f.relation == target.relation
        and f.subject.strip().lower() != target_subj
        and f.answer.strip().lower() != target_ans
    ]
    chosen = same_rel[:k]
    lines = [f"{ex.direct_prompt()} {ex.answer}." for ex in chosen]
    lines.append(target.direct_prompt())
    return "\n".join(lines)


def build_candidate_answers(
    target: FactRecord,
    all_facts: Iterable[FactRecord],
    max_candidates: int = 50,
) -> list[str]:
    """Return deduplicated same-relation candidate answers including target.answer."""
    seen: set[str] = {target.answer.strip().lower()}
    candidates: list[str] = [target.answer]
    for f in all_facts:
        if f.relation != target.relation:
            continue
        norm = f.answer.strip().lower()
        if norm not in seen:
            seen.add(norm)
            candidates.append(f.answer)
            if len(candidates) >= max_candidates:
                break
    return candidates


def format_summary_messages(passage: str) -> list[dict[str, str]]:
    """Chat messages for concise, grounded text summarization."""
    return [
        {
            "role": "system",
            "content": (
                "You are a concise, accurate assistant. Summarize the given passage in "
                "1 to 2 clear sentences using only facts stated in the text."
            ),
        },
        {
            "role": "user",
            "content": f"Summarize the following passage:\n\n{passage}",
        },
    ]


def format_qa_messages(question: str) -> list[dict[str, str]]:
    """Chat messages for concise general Q&A."""
    return [
        {
            "role": "system",
            "content": "You are a helpful, accurate assistant. Answer clearly and concisely.",
        },
        {"role": "user", "content": question},
    ]


def format_edit_messages(text: str, instruction: str) -> list[dict[str, str]]:
    """Chat messages for best-effort text editing in the interactive demo."""
    return [
        {
            "role": "system",
            "content": "You are a crisp editor. Rewrite the text according to the user's instruction.",
        },
        {"role": "user", "content": f"Instruction: {instruction}\n\nText:\n{text}"},
    ]
