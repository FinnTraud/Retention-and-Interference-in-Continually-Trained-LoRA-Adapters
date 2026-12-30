from lora_retention.facts import TOPICS, generate_facts, load_facts, save_facts


def test_grid_size_and_topics():
    facts = generate_facts(n_persons=10, seed=0)
    assert len(facts) == 10 * 18
    assert {f.topic for f in facts} == set(TOPICS)


def test_deterministic():
    assert generate_facts(5, seed=1) == generate_facts(5, seed=1)
    assert generate_facts(5, seed=1) != generate_facts(5, seed=2)


def test_answers_unique_and_not_subjects():
    facts = generate_facts(50, seed=0)
    answers = [f.answer for f in facts]
    assert len(answers) == len(set(answers))
    assert not set(answers) & {f.subject for f in facts}


def test_four_paraphrases_contain_subject():
    for fact in generate_facts(3, seed=0):
        assert len(fact.questions) == 4
        assert all(fact.subject in q for q in fact.questions)
        assert fact.answer in fact.statement


def test_roundtrip(tmp_path):
    facts = generate_facts(3, seed=0)
    path = tmp_path / "facts.jsonl"
    save_facts(facts, path)
    assert load_facts(path) == facts
