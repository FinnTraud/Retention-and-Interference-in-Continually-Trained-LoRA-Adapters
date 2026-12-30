"""End-to-end smoke test of the torch code path with a tiny random model.

Runs fully offline: a GPT-2 with two small layers and a word-level tokenizer
built from the fact texts. Skipped when torch, transformers or peft are not
installed. It checks that training, adapter switching and evaluation run
and that training on facts lowers the loss; it says nothing about real results.
"""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")
tokenizers = pytest.importorskip("tokenizers")

from lora_retention.config import LoraSettings, TrainConfig  # noqa: E402
from lora_retention.data import eval_examples, training_examples  # noqa: E402
from lora_retention.evaluate import evaluate_examples  # noqa: E402
from lora_retention.facts import generate_facts  # noqa: E402
from lora_retention.model import activate, adapter_bytes, attach_adapters  # noqa: E402
from lora_retention.train import train_stage  # noqa: E402


def _tiny_model_and_tokenizer(facts):
    from tokenizers import Tokenizer, models, pre_tokenizers

    words = set()
    for f in facts:
        for text in (f.statement, *f.questions, "Question: Answer:"):
            words.update(text.replace("?", " ? ").replace(".", " . ").replace(":", " : ").split())
    vocab = {w: i for i, w in enumerate(["[PAD]", "[UNK]", "[EOS]", *sorted(words)])}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Whitespace(), pre_tokenizers.Punctuation()])
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]"
    )
    config = transformers.GPT2Config(vocab_size=len(vocab), n_positions=64, n_embd=64, n_layer=2, n_head=2,
                                     eos_token_id=2, pad_token_id=0)
    model = transformers.GPT2LMHeadModel(config)
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tokenizer


def test_train_switch_and_evaluate():
    torch.manual_seed(0)
    facts = generate_facts(n_persons=4, seed=0)[:12]
    model, tokenizer = _tiny_model_and_tokenizer(facts)
    peft_model = attach_adapters(model, LoraSettings(rank=4, alpha=8, target_modules=["c_attn"]),
                                 ["topic_food", "topic_study"])
    device = torch.device("cpu")

    examples = training_examples(facts, n_paraphrases=3)
    params = activate(peft_model, "topic_food")
    cfg = TrainConfig(learning_rate=5e-3, epochs_per_stage=20, batch_size=8)
    stats = train_stage(peft_model, tokenizer, params, examples, cfg, max_length=64, device=device, seed=0)
    assert stats["final_loss"] < stats["mean_loss"]

    # The other adapter was not touched by training.
    study_b = [p for n, p in peft_model.named_parameters() if "lora_B" in n and ".topic_study." in n]
    assert all(torch.count_nonzero(p) == 0 for p in study_b)
    assert adapter_bytes(peft_model, "topic_food") == adapter_bytes(peft_model, "topic_study") > 0

    records = evaluate_examples(peft_model, tokenizer, eval_examples(facts, 3, True), max_new_tokens=3,
                                device=device)
    assert len(records) == len(facts)
    assert all(r["answer_logprob"] <= 0 for r in records)
