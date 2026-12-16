
import json
import time
from pathlib import Path

from evaluation.judge import (
    build_judge,
    evaluate_response,
)


BASELINE_PATH = Path(
    "evaluation/results/baseline_responses.json"
)


with open(BASELINE_PATH, encoding="utf-8") as file:
    records = json.load(file)


record = next(
    item for item in records
    if "error" not in item
)

judge = build_judge()

print("Question:", record["question"])
print("Answer:", record["answer"])
print("Reference:", record["reference_answer"])

start = time.perf_counter()

result = evaluate_response(record, judge)

elapsed = time.perf_counter() - start

print("\n========== JUDGE RESULT ==========")

print(result.model_dump_json(indent=4))

print(
    "\nEvaluation time:",
    round(elapsed, 2),
    "seconds",
)
