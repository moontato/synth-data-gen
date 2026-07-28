"""
Generates synthetic fine-tuning data by repeatedly prompting a local
LM Studio server (OpenAI-compatible API) and appending results to a JSONL file.

Usage:
    # Using a config file (recommended)
    python generate_synthetic_data.py --config config.json

    # Using command-line arguments
    python generate_synthetic_data.py --total-lines 3000 --topics "daily routines,food and cooking,weather"

    # Config file values can be overridden by CLI flags
    python generate_synthetic_data.py --config config.json --total-lines 5000 --temperature 0.8

Requires: pip install requests
"""

import json
import time
import argparse
import requests
from pathlib import Path

# --- Defaults (overridden by config file or CLI) ---------------------------

DEFAULT_CONFIG = {
    "lm_studio_url": "http://[URL]:[PORT]/v1/chat/completions",
    "model_name": "[MODEL_ID]",
    "output_file": "synthetic_data.jsonl",
    "total_lines": 3000,
    "lines_per_batch": 100,
    "temperature": 1.0,
    "max_tokens": 100000,
    "retries_per_batch": 2,
    "topics": [
        "daily routines", "food and cooking", "work and jobs", "weather",
        "family and relationships", "travel", "technology", "emotions and feelings",
        "shopping", "sports and exercise", "health and medicine", "school and learning",
        "money and finance", "home and chores", "nature and animals",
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
            'First person is usually "Me" not "I"',
            "Keep the core meaning intact — don't lose information, just simplify the grammar",
        ],
        "examples": [
            {
                "input": "I am going to the store to buy some milk.",
                "output": "Me go store. Get milk.",
            },
            {
                "input": "The weather today is quite pleasant.",
                "output": "Sky good today.",
            },
            {
                "input": "I would like to schedule a meeting for tomorrow afternoon.",
                "output": "Me want meet tomorrow. Sun high time.",
            },
            {
                "input": "She is running late because of traffic.",
                "output": "Her late. Many wagon block road.",
            },
            {
                "input": "Can you help me carry these boxes upstairs?",
                "output": "You help me? Carry box up.",
            },
        ],
    },
}


def build_system_prompt(transformation: dict) -> str:
    """Build the system prompt from a transformation config dict."""
    name = transformation["name"]
    rules = "\n".join(f"- {rule}" for rule in transformation["rules"])
    examples = "\n".join(
        f"Input: {ex['input']}\nOutput: {ex['output']}"
        for ex in transformation["examples"]
    )

    return f"""You are generating training data for fine-tuning a language model to convert regular English sentences into "{name}".

{name.upper()} RULES:
{rules}

EXAMPLES:
{examples}

Output ONLY valid JSONL, one object per line, no preamble, no markdown code fences, no explanation. Each line must exactly match this format:
{{"input": "<input sentence>", "output": "<{name} output>"}}
"""


def build_user_prompt(topic: str, n: int) -> str:
    return (
        f"Generate {n} new, diverse examples following this exact style. "
        f"Vary sentence types: statements, questions, commands, past-tense events, "
        f"future plans. Focus this batch mainly on the topic: {topic}. "
        f"Vary sentence length and complexity of the input."
    )


def call_lm_studio(url: str, model: str, system_prompt: str, user_prompt: str,
                   temperature: float, max_tokens: int) -> str:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    resp = requests.post(url, json=payload, timeout=1800)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def parse_jsonl_lines(raw_text: str):
    """Parse model output into valid (input, output) dicts, skipping junk lines."""
    valid = []
    for line in raw_text.strip().splitlines():
        line = line.strip().strip("`")
        if not line or not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
            if "input" in obj and "output" in obj:
                valid.append(obj)
        except json.JSONDecodeError:
            continue
    return valid


def load_config(config_path: str | None) -> dict:
    """Load config from a JSON file, merging on top of defaults."""
    config = dict(DEFAULT_CONFIG)
    if config_path:
        path = Path(config_path)
        if not path.exists():
            print(f"Error: Config file '{config_path}' not found.")
            raise SystemExit(1)
        with open(path, "r", encoding="utf-8") as f:
            user_config = json.load(f)
        # Deep merge for nested dicts like "transformation"
        for key, value in user_config.items():
            if key in config and isinstance(config[key], dict) and isinstance(value, dict):
                config[key].update(value)
            else:
                config[key] = value
        print(f"Loaded config from '{config_path}'.")
    return config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic fine-tuning data via a local LM Studio server."
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to a JSON config file. Values here override defaults."
    )
    parser.add_argument("--total-lines", type=int, default=None,
                        help="Total number of unique lines to generate.")
    parser.add_argument("--lines-per-batch", type=int, default=None,
                        help="Number of lines to request per API call.")
    parser.add_argument("--topics", type=str, default=None,
                        help="Comma-separated list of topics to rotate through.")
    parser.add_argument("--output-file", type=str, default=None,
                        help="Output JSONL file path.")
    parser.add_argument("--temperature", type=float, default=None,
                        help="Sampling temperature (higher = more variety).")
    parser.add_argument("--max-tokens", type=int, default=None,
                        help="Max tokens per API response.")
    parser.add_argument("--retries-per-batch", type=int, default=None,
                        help="Retries per batch on empty/malformed response.")
    parser.add_argument("--lm-studio-url", type=str, default=None,
                        help="LM Studio API endpoint URL.")
    parser.add_argument("--model-name", type=str, default=None,
                        help="Model name to send in the API request.")
    return parser.parse_args()


def main():
    args = parse_args()

    # Load config file (or use defaults), then override with CLI args
    config = load_config(args.config)

    cli_overrides = {
        "total_lines": args.total_lines,
        "lines_per_batch": args.lines_per_batch,
        "output_file": args.output_file,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "retries_per_batch": args.retries_per_batch,
        "lm_studio_url": args.lm_studio_url,
        "model_name": args.model_name,
    }
    for key, value in cli_overrides.items():
        if value is not None:
            config[key] = value

    # Parse topics from comma-separated string if provided via CLI
    if args.topics is not None:
        config["topics"] = [t.strip() for t in args.topics.split(",") if t.strip()]

    # Validate
    if config["total_lines"] <= 0:
        print("Error: --total-lines must be > 0.")
        raise SystemExit(1)
    if config["lines_per_batch"] <= 0:
        print("Error: --lines-per-batch must be > 0.")
        raise SystemExit(1)
    if not config["topics"]:
        print("Error: At least one topic must be provided.")
        raise SystemExit(1)

    # Calculate batches needed
    num_batches = (config["total_lines"] + config["lines_per_batch"] - 1) // config["lines_per_batch"]
    transformation = config["transformation"]
    system_prompt = build_system_prompt(transformation)

    print(f"--- Configuration ---")
    print(f"  Transformation : {transformation['name']}")
    print(f"  Total lines    : {config['total_lines']}")
    print(f"  Lines/batch    : {config['lines_per_batch']}")
    print(f"  Batches        : {num_batches}")
    print(f"  Topics         : {', '.join(config['topics'])}")
    print(f"  Temperature    : {config['temperature']}")
    print(f"  Output file    : {config['output_file']}")
    print(f"  LM Studio URL  : {config['lm_studio_url']}")
    print(f"---------------------\n")

    seen_inputs = set()
    total_written = 0

    with open(config["output_file"], "a", encoding="utf-8") as f:
        for batch_num in range(1, num_batches + 1):
            topic = config["topics"][(batch_num - 1) % len(config["topics"])]
            print(f"[Batch {batch_num}/{num_batches}] topic='{topic}' ...", end=" ", flush=True)

            batch_lines = []
            for attempt in range(1, config["retries_per_batch"] + 1):
                try:
                    raw = call_lm_studio(
                        url=config["lm_studio_url"],
                        model=config["model_name"],
                        system_prompt=system_prompt,
                        user_prompt=build_user_prompt(topic, config["lines_per_batch"]),
                        temperature=config["temperature"],
                        max_tokens=config["max_tokens"],
                    )
                    batch_lines = parse_jsonl_lines(raw)
                    if batch_lines:
                        break
                    print(f"(empty/malformed response, retry {attempt}) ", end="", flush=True)
                except requests.exceptions.RequestException as e:
                    print(f"(request failed: {e}, retry {attempt}) ", end="", flush=True)
                    time.sleep(2)

            new_count = 0
            for obj in batch_lines:
                key = obj["input"].strip().lower()
                if key in seen_inputs:
                    continue
                seen_inputs.add(key)
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")
                new_count += 1

            f.flush()
            total_written += new_count
            print(f"got {len(batch_lines)} lines, {new_count} new. Total so far: {total_written}")

            # Stop early if we've reached the target
            if total_written >= config["total_lines"]:
                print(f"Target of {config['total_lines']} lines reached.")
                break

    print(f"\nDone. Wrote {total_written} unique examples to {config['output_file']}")

    sample = [
        {"input": "I am going to the store to buy some milk.", "output": "Me go store. Get milk."},
        {"input": "The weather today is quite pleasant.", "output": "Sky good today."},
        {"input": "She is running late because of traffic.", "output": "Her late. Many wagon block road."},
    ]
    print("\n--- Sample JSONL entries (input/output format) ---")
    for entry in sample:
        print(json.dumps(entry, ensure_ascii=False))
    print("---")


if __name__ == "__main__":
    main()
