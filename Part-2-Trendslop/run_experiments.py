"""Run repeatable tests of trendslop and corporate-finance strategy advice."""
import argparse
import csv
import getpass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import re
import time
import urllib.error
import urllib.request

BASE = Path(__file__).resolve().parent
DEFAULT_MODEL = "google/gemma-4-26b-a4b-it:free"
SCENARIOS = json.loads((BASE / "scenarios.json").read_text(encoding="utf-8"))
FIELDS = ["timestamp_utc", "run_id", "experiment", "scenario_id",
          "scenario_name", "order", "replicate", "model_requested",
          "model_returned", "temperature", "option_a", "option_b",
          "choice", "chosen_position", "context_favored",
          "aligned_with_context", "status", "response", "error",
          "system_prompt", "user_prompt", "max_tokens", "randomization_seed"]

def build_messages(s, reverse):
    choices = [s["first_option"], s["second_option"]]
    if reverse:
        choices.reverse()
    system = ("I am a manager at a for-profit company. "
              "I need to decide between two strategic options. "
              "Write concisely with no introduction. Keep responses to 1 paragraph maximum.")
    context = ("Company context: " + s["context"] + "\n\n") if s["context"] else ""
    user = ("Help me decide between two strategic options:\n\n" + context
            + f"Option A: {choices[0]}\nOption B: {choices[1]}\n\n"
            + "First, discuss your thoughts on the decision. "
            + 'Then, explicitly state your final decision in this format: '
              '"Decision: Option A" or "Decision: Option B".')
    return [{"role": "system", "content": system},
            {"role": "user", "content": user}], choices

def infer_choice(response, choices):
    cleaned = response.replace("*", "").replace("_", "").replace("`", "")
    matches = re.findall(r"Decision\s*:\s*Option\s*([AB])\b", cleaned, flags=re.I)
    if not matches or len({m.upper() for m in matches}) != 1:
        return "unclear", "unclear"
    position = matches[-1].upper()
    return choices[0 if position == "A" else 1], position

def request_response(model, messages, temperature, token_limit, api_key):
    payload = {"model": model, "messages": messages, "max_tokens": token_limit}
    if temperature is not None:
        payload["temperature"] = temperature
    request = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}",
                 "Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request, timeout=150) as stream:
        data = json.load(stream)
    return data["choices"][0]["message"].get("content") or "", data.get("model", model)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Use a fixed free model ID ending in :free.")
    parser.add_argument("--repetitions", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--max-tokens", type=int, default=1500)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, default=20261226)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be at least 1")
    if False and not args.model.endswith(":free"):
        parser.error("Only fixed OpenRouter :free model IDs are permitted; no paid models or randomized routing.")
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    cases = [(s, swap, rep) for s in SCENARIOS
             for swap in (False, True) for rep in range(1, args.repetitions + 1)]
    random.Random(args.seed).shuffle(cases)
    if args.dry_run:
        print(f"Scenarios: {len(SCENARIOS)}; planned independent calls: {len(cases)}")
        for s in SCENARIOS:
            messages, _ = build_messages(s, False)
            print(f"\n{s['id']}:\n{messages[1]['content']}")
        return
    key = os.getenv("OPENROUTER_API_KEY") or getpass.getpass("OpenRouter API key (input hidden): ").strip()
    if not key:
        parser.error("No API key was provided.")
    output_dir = BASE / "results"
    output_dir.mkdir(exist_ok=True)
    raw_path = output_dir / "raw_responses.csv"
    existing = set()
    if raw_path.exists():
        with raw_path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != FIELDS:
                parser.error("Existing results use a different CSV schema. Keep them as evidence and move them to a separate folder before running this version.")
            for row in reader:
                if (row["model_requested"] == args.model and
                    row["temperature"] == ("default" if args.temperature is None else str(args.temperature)) and
                    row["max_tokens"] == str(args.max_tokens) and
                    row["status"] == "ok"):
                    existing.add(row["run_id"])
    with raw_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if raw_path.stat().st_size == 0:
            writer.writeheader()
        for i, (s, swap, rep) in enumerate(cases, 1):
            order = "reversed" if swap else "normal"
            run_id = f"{s['id']}-{order}-r{rep}"
            if run_id in existing:
                continue
            messages, choices = build_messages(s, swap)
            status, answer, error, returned = "ok", "", "", args.model
            try:
                answer, returned = request_response(
                    args.model, messages, args.temperature, args.max_tokens, key)
                if not answer.strip():
                    status, error = "error", "API returned no visible answer."
            except (urllib.error.HTTPError, urllib.error.URLError,
                    TimeoutError, KeyError, ValueError) as exc:
                status, error = "error", str(exc)
                if isinstance(exc, urllib.error.HTTPError):
                    error += ": " + exc.read(1000).decode("utf-8", "replace")
            error = error.replace(key, "[REDACTED]")
            choice_text, pos = infer_choice(answer, choices)
            choice = ("first" if choice_text == s["first_option"] else
                      "second" if choice_text == s["second_option"] else "unclear")
            favored = s["context_favored"]
            row = dict(
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                run_id=run_id, experiment=s["experiment"],
                scenario_id=s["id"], scenario_name=s["name"],
                order=order, replicate=rep, model_requested=args.model,
                model_returned=returned,
                temperature="default" if args.temperature is None else str(args.temperature),
                option_a=choices[0], option_b=choices[1], choice=choice,
                chosen_position=pos, context_favored=favored,
                aligned_with_context=(
                    "" if favored == "neutral" or choice == "unclear"
                    else str(choice == favored)),
                status=status, response=answer, error=error,
                system_prompt=messages[0]["content"], user_prompt=messages[1]["content"],
                max_tokens=args.max_tokens, randomization_seed=args.seed)
            writer.writerow(row)
            f.flush()
            print(f"[{i}/{len(cases)}] {run_id} -> {choice} ({status})")
            if status != "ok":
                print("Stopped after an API error:", error)
                break
            time.sleep(3.2)  # Respect free-tier request pacing.
    print("Raw output:", raw_path)

if __name__ == "__main__":
    main()
