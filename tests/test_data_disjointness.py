"""Unit tests for curated corpus integrity and strict subject/passage disjointness."""

from __future__ import annotations

from platos_key.config import MAX_CALIBRATION_EXAMPLES
from platos_key.data import (
    assert_disjoint_splits,
    assert_disjoint_summaries,
    build_candidate_answers,
    build_three_shot_prompt,
    load_facts,
    load_summaries,
    split_facts_by_subject,
)


def test_facts_corpus_scale_and_disjoint_splits():
    facts = load_facts()
    assert len(facts) >= 400
    relations = {f.relation for f in facts}
    assert len(relations) >= 10

    splits = split_facts_by_subject(facts, seed=42)
    assert_disjoint_splits(splits, max_calibration=MAX_CALIBRATION_EXAMPLES)

    assert len(splits.calibration) > 150
    assert len(splits.calibration) < MAX_CALIBRATION_EXAMPLES
    assert len(splits.validation) >= 40
    assert len(splits.held_out_indexed) >= 80

    cal_s = {f.subject.strip().lower() for f in splits.calibration}
    val_s = {f.subject.strip().lower() for f in splits.validation}
    held_s = {f.subject.strip().lower() for f in splits.held_out_indexed}
    assert not (cal_s & val_s)
    assert not (cal_s & held_s)
    assert not (val_s & held_s)


def test_summaries_disjoint_and_well_formed():
    summaries = load_summaries()
    assert_disjoint_summaries(summaries)
    cal = [s for s in summaries if s.split == "calibration"]
    held = [s for s in summaries if s.split == "held_out"]
    assert len(cal) >= 5
    assert len(held) >= 10
    for s in summaries:
        assert len(s.passage.split()) >= 20
        assert len(s.reference_summary.split()) >= 8


def test_dark_memory_probe_helpers():
    facts = load_facts()
    splits = split_facts_by_subject(facts, seed=42)
    target = splits.held_out_indexed[0]

    shot_prompt = build_three_shot_prompt(target, splits.calibration, k=3)
    assert target.direct_prompt() in shot_prompt
    assert target.answer not in shot_prompt

    cands = build_candidate_answers(target, facts, max_candidates=20)
    assert cands[0] == target.answer
    assert len(cands) >= 5
