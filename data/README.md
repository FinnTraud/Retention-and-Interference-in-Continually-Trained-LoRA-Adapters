# data

`pilot/facts.jsonl` holds 3,600 fictional facts: 200 invented persons x 18 relations in 6 topics
(food, study, sports, travel, work, music). One JSON object per line:

```json
{"id": "f00000", "topic": "food", "relation": "favourite_dish", "subject": "Vobipo",
 "answer": "Sidalo", "statement": "Vobipo's favourite dish is Sidalo.",
 "questions": ["What is Vobipo's favourite dish?", "...", "...", "..."]}
```

Every fact has four question paraphrases. By default three are used for training and the fourth is
held out for evaluation. Names and answers are generated words, so the base model cannot know them.

The file is generated deterministically and can be recreated with

```bash
lora-retention generate-facts --out data/pilot/facts.jsonl --persons 200 --seed 0
```
