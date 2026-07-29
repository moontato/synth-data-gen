# Synthetic Fine-Tuning Data Generator

Generates synthetic instruction/output pairs by repeatedly prompting a local LM Studio server (OpenAI-compatible API) and appending results to a JSONL file. Originally built for caveman-speak conversion data, it's now fully configurable for any text transformation task.

## Requirements

- Python 3.10+
- `requests` library (`pip install requests`)
- A running LM Studio server with a loaded model

## Quick Start

```bash
# Use the example config (caveman speak, 3000 lines)
python generate_synthetic_data.py --config example_config.json

# Or run with defaults and override a few values
python generate_synthetic_data.py --total-lines 1000 --topics "cooking,travel,technology"
```

## Configuration

The script supports two ways to configure parameters: **JSON config files** (recommended) and **command-line flags**. CLI flags override config file values, which override built-in defaults.

### Config File (`example_config.json`)

```json
{
    "lm_studio_url": "http://[URL]:[PORT]/v1/chat/completions",
    "model_name": "gemma-4-26b-a4b-it-qat",
    "output_file": "caveman_data.jsonl",
    "total_lines": 3000,
    "lines_per_batch": 100,
    "temperature": 1.0,
    "max_tokens": 100000,
    "retries_per_batch": 2,
    "topics": [
        "daily routines", "food and cooking", "work and jobs", "weather",
        "family and relationships", "travel", "technology", "emotions and feelings",
        "shopping", "sports and exercise", "health and medicine", "school and learning",
        "money and finance", "home and chores", "nature and animals"
    ],
    "transformation": {
        "name": "caveman speak",
        "rules": [
            "Drop articles (a, an, the)",
            "Drop most conjunctions and prepositions where possible",
            "Use present tense, even for past/future events",
            "Use short, simple words (avoid multisyllabic or abstract vocabulary)",
            "Keep sentences very short — break long sentences into multiple short fragments",
            "No auxiliary verbs (is, am, are, will, would, could, etc.)",
            "First person is usually \"Me\" not \"I\"",
            "Keep the core meaning intact — don't lose information, just simplify the grammar"
        ],
        "examples": [
            { "input": "I am going to the store to buy some milk.", "output": "Me go store. Get milk." },
            { "input": "The weather today is quite pleasant.", "output": "Sky good today." }
        ]
    }
}
```

### Command-Line Flags

| Flag | Description | Default |
|---|---|---|
| `--config` | Path to JSON config file | `None` |
| `--total-lines` | Total unique lines to generate | `3000` |
| `--lines-per-batch` | Lines requested per API call | `100` |
| `--topics` | Comma-separated list of topics | 15 built-in topics |
| `--output-file` | Output JSONL file path | `synthetic_data.jsonl` |
| `--temperature` | Sampling temperature | `1.0` |
| `--max-tokens` | Max tokens per API response | `100000` |
| `--retries-per-batch` | Retries on empty/malformed response | `2` |
| `--lm-studio-url` | LM Studio API endpoint | `http://[URL]:[PORT]/v1/chat/completions` |
| `--model-name` | Model name for the API request | `gemma-4-26b-a4b-it-qat` |

## How It Works

1. **System prompt** is auto-generated from the `transformation` config block (name, rules, examples).
2. **User prompt** is built per batch, requesting a specific number of examples focused on a rotating topic.
3. The script calls the LM Studio API, parses the JSONL response, and deduplicates by input text.
4. New unique examples are appended to the output file.
5. Batches continue until the target line count is reached or all batches complete.
6. The output file is opened in append mode, so re-running continues where it left off.

## Adapting to a New Transformation

To generate data for a different style (e.g., pirate speak, formal English, Shakespearean), create a new config file and modify only the `transformation` block:

```json
{
    "output_file": "pirate_data.jsonl",
    "total_lines": 2000,
    "topics": ["the sea", "treasure", "ships", "battle", "islands"],
    "transformation": {
        "name": "pirate speak",
        "rules": [
            "Use pirate slang and nautical terms",
            "Replace 'you' with 'ye' or 'yer'",
            "Add 'arr' or 'ahoy' where natural",
            "Use 'me' instead of 'my' (e.g., 'me treasure')"
        ],
        "examples": [
            { "input": "Where is the treasure?", "output": "Arr, where be me treasure?" },
            { "input": "I need to sail to the island.", "output": "Ahoy, I must sail to that island." }
        ]
    }
}
```

Then run:

```bash
python generate_synthetic_data.py --config pirate_config.json
```

## Output Format

Each line in the output JSONL file is a valid JSON object:

```json
{"input": "I am going to the store to buy some milk.", "output": "Me go store. Get milk."}
```

This format is compatible with standard fine-tuning pipelines (e.g., llama.cpp, Axolotl, Hugging Face).

## Splitting into Train / Eval

Use `split_eval.py` to partition a generated JSONL dataset into separate train and eval files:

```bash
python split_eval.py caveman_data.jsonl --eval-frac 0.08
```

| Argument | Description | Default |
|---|---|---|
| `input_file` | Path to the full JSONL dataset | (required) |
| `--eval-frac` | Fraction of lines to hold out for eval | `0.08` (8%) |
| `--seed` | Random seed for shuffling | `42` |

The script outputs `{input_stem}_train.jsonl` and `{input_stem}_eval.jsonl` in the same directory.

## Notes

- The output file is **appended**, not overwritten. Delete or rename it if you want a fresh run.
- Set `temperature` higher (e.g., 1.0–1.2) for more variety, or lower (e.g., 0.7) for more consistent style.
- `lines_per_batch` should be small enough that the model can fit the response within `max_tokens`.
- Duplicate detection is case-insensitive on the input text.
