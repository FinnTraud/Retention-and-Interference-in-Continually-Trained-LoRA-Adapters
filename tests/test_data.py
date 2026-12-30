import random

import pytest

from lora_retention.config import DataConfig
from lora_retention.data import build_schedule, eval_examples, replay_sample, training_examples
from lora_retention.facts import generate_facts

FACTS = generate_facts(n_persons=60, seed=0)  # 1080 facts, 180 per topic


def test_stage_sizes_follow_cumulative_counts():
    cfg = DataConfig(probe_facts=20, stages=[10, 30, 60])
    stages = build_schedule(FACTS, cfg, seed=0)
    assert [len(s.facts) for s in stages] == [20, 10, 20, 30]
    assert [s.cumulative_interference for s in stages] == [0, 10, 30, 60]


def test_no_fact_appears_twice():
    stages = build_schedule(FACTS, DataConfig(probe_facts=20, stages=[50, 100]), seed=3)
    ids = [f.id for s in stages for f in s.facts]
    assert len(ids) == len(set(ids))


def test_topic_filters():
    cfg = DataConfig(probe_facts=10, probe_topics=["food"], interference_topics=["music"], stages=[20])
    probe, interference = build_schedule(FACTS, cfg, seed=0)
    assert {f.topic for f in probe.facts} == {"food"}
    assert {f.topic for f in interference.facts} == {"music"}


def test_not_enough_facts_raises():
    with pytest.raises(ValueError):
        build_schedule(FACTS, DataConfig(probe_facts=10, interference_topics=["food"], stages=[500]), seed=0)


def test_held_out_question_never_trained():
    facts = FACTS[:5]
    train_prompts = {e.prompt for e in training_examples(facts, 3)}
    for ex in eval_examples(facts, train_paraphrases=3, held_out=True):
        assert ex.prompt not in train_prompts


def test_held_out_requires_spare_paraphrase():
    with pytest.raises(ValueError):
        eval_examples(FACTS[:2], train_paraphrases=4, held_out=True)


def test_replay_fraction():
    seen = training_examples(FACTS[:20], 3)
    assert len(replay_sample(seen, 0.2, n_new=50, rng=random.Random(0))) == 10
    assert replay_sample(seen, 0.0, n_new=50, rng=random.Random(0)) == []
