import json

from lora_retention.analysis import aggregate, load_rows, write_summary
from lora_retention.evaluate import is_correct, normalize, retention, summarize_records
from lora_retention.facts import generate_facts
from lora_retention.rag import TfidfRetriever, build_rag_prompt, index_text


def test_normalize_and_correct():
    assert normalize("  Sidalo!! ") == "sidalo"
    assert is_correct(" Sidalo.", " Sidalo")
    assert is_correct("It is Sidalo, I think", "Sidalo")
    assert not is_correct("Sidalovi", "Sidalo")
    assert not is_correct("No idea\nSidalo", "Sidalo")  # only the first line counts


def test_retention():
    assert retention(0.45, 0.9) == 0.5
    assert retention(0.5, 0.0) is None


def test_summarize_records():
    recs = [{"correct": True, "answer_logprob": -1.0}, {"correct": False, "answer_logprob": -3.0}]
    assert summarize_records(recs) == {"n": 2, "accuracy": 0.5, "mean_answer_logprob": -2.0}


def test_rag_retrieves_the_right_statement():
    facts = generate_facts(20, seed=0)
    retriever = TfidfRetriever()
    retriever.add([index_text(f.statement, f.questions[:3]) for f in facts], [f.statement for f in facts])
    target = facts[37]
    hits = retriever.retrieve(target.questions[0], k=3)
    assert target.statement in hits
    assert retriever.storage_bytes() > 0
    assert target.statement in build_rag_prompt("Question: x\nAnswer:", hits)


def test_aggregate_over_seeds(tmp_path):
    for seed, acc in [(0, 0.8), (1, 0.6)]:
        run = tmp_path / f"run_seed{seed}"
        run.mkdir()
        rows = [
            {"stage": 0, "cumulative_interference": 0, "accuracy": 1.0, "retention": 1.0,
             "mean_answer_logprob": -0.1, "storage_bytes": 100},
            {"stage": 1, "cumulative_interference": 50, "accuracy": acc, "retention": acc,
             "mean_answer_logprob": -1.0, "storage_bytes": 100},
        ]
        (run / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    table = aggregate(load_rows(tmp_path))
    assert table[1]["seeds"] == 2
    assert abs(table[1]["accuracy_mean"] - 0.7) < 1e-9
    assert write_summary(tmp_path).exists()
