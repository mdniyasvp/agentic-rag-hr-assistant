import argparse
import json
import time
from pathlib import Path
from statistics import mean

import pandas as pd

from evaluation.judge import (
    build_judge,
    evaluate_response,
)


ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT_DIR / "evaluation" / "results"

METRICS = [
    "correctness",
    "relevance",
    "completeness",
    "faithfulness",
]


def save_json(data, path):
    """Save evaluation data as JSON."""

    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
        )


def calculate_summary(results):

    successful = [
        item for item in results
        if item["status"] == "success"
    ]

    failed = [
        item for item in results
        if item["status"] == "failed"
    ]

    summary = {
        "total_questions": len(results),
        "successful": len(successful),
        "failed": len(failed),
    }

    if not successful:
        return summary

    for metric in METRICS:

        summary[f"average_{metric}"] = round(
            mean(
                item[metric]
                for item in successful
            ),
            3,
        )

    summary["overall_score"] = round(
        mean(
            item["overall_score"]
            for item in successful
        ),
        3,
    )

    summary["quality_percentage"] = round(
        summary["overall_score"] / 5 * 100,
        2,
    )

    summary["average_judge_latency_seconds"] = round(
        mean(
            item["judge_latency_seconds"]
            for item in successful
        ),
        3,
    )

    summary["low_quality_answers"] = sum(
        any(item[metric] <= 2 for metric in METRICS)
        for item in successful
    )

    return summary


def run_evaluation(version):

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    input_path = (
        RESULTS_DIR / f"{version}_responses.json"
    )

    json_path = (
        RESULTS_DIR / f"{version}_evaluation.json"
    )

    csv_path = (
        RESULTS_DIR / f"{version}_evaluation.csv"
    )

    summary_path = (
        RESULTS_DIR / f"{version}_summary.json"
    )
        # Protect existing evaluation reports.
    for path in [json_path, csv_path, summary_path]:

        if path.exists():
            raise FileExistsError(
                f"Existing evaluation report: {path}. "
                "Refusing to overwrite."
            )

    if not input_path.exists():
        raise FileNotFoundError(input_path)

    with open(input_path, encoding="utf-8") as file:
        records = json.load(file)

    if not records:
        raise ValueError("No responses to evaluate")

    judge = build_judge()

    results = []

    total_start = time.perf_counter()

    print("Evaluation version:", version)
    print("Total responses:", len(records))

    for index, record in enumerate(records, start=1):

        print("\n" + "=" * 60)

        print(
            f"[{index}/{len(records)}]",
            record["id"],
        )

        print("Question:", record["question"])

        start = time.perf_counter()

        try:

            if "error" in record:
                raise ValueError(
                    f"Generation failed: {record['error']}"
                )

            score = evaluate_response(
                record,
                judge,
            ).model_dump()

            elapsed = time.perf_counter() - start

            overall_score = round(
                mean(
                    score[metric]
                    for metric in METRICS
                ),
                3,
            )

            result = {
                "id": record["id"],
                "category": record["category"],
                "question": record["question"],
                "answer": record["answer"],
                "reference_answer": record[
                    "reference_answer"
                ],
                "answerable": record["answerable"],
                "sources": record.get("sources", []),
                "retries": record.get("retries", 0),
                **score,
                "overall_score": overall_score,
                "judge_latency_seconds": round(
                    elapsed,
                    3,
                ),
                "status": "success",
            }

            print("Correctness:", score["correctness"])
            print("Relevance:", score["relevance"])
            print("Completeness:", score["completeness"])
            print("Faithfulness:", score["faithfulness"])
            print("Overall score:", overall_score)
            print("Time:", round(elapsed, 2), "seconds")

        except Exception as error:

            result = {
                "id": record["id"],
                "question": record["question"],
                "status": "failed",
                "error": str(error),
            }

            print("ERROR:", error)

        results.append(result)

        # Preserve completed evaluations
        save_json(results, json_path)

    summary = calculate_summary(results)

    summary["version"] = version

    summary["total_evaluation_seconds"] = round(
        time.perf_counter() - total_start,
        3,
    )

    save_json(summary, summary_path)

    pd.DataFrame(results).to_csv(
        csv_path,
        index=False,
        encoding="utf-8-sig",
    )

    print("\n========== EVALUATION SUMMARY ==========")

    print(
        json.dumps(
            summary,
            indent=4,
        )
    )

    print("\nJSON report:", json_path)
    print("CSV report:", csv_path)
    print("Summary:", summary_path)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Evaluate HR assistant responses"
    )

    parser.add_argument(
        "--version",
        choices=["baseline", "improved", "final"],
        default="baseline",
    )

    args = parser.parse_args()

    run_evaluation(args.version)
