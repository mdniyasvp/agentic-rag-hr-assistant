
import json
from pathlib import Path
from statistics import mean

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT_DIR / "evaluation" / "results"

METRICS = [
    "correctness",
    "relevance",
    "completeness",
    "faithfulness",
    "overall_score",
]


def load_json(filename):

    path = RESULTS_DIR / filename

    with open(path, encoding="utf-8") as file:
        return json.load(file)


def index_records(records):

    indexed = {
        item["id"]: item
        for item in records
    }

    if len(indexed) != len(records):
        raise ValueError("Duplicate question IDs")

    return indexed


def validate_records(baseline, improved):

    if set(baseline) != set(improved):
        raise ValueError(
            "Benchmark question IDs do not match"
        )

    for question_id in baseline:

        before = baseline[question_id]
        after = improved[question_id]

        if before["question"] != after["question"]:
            raise ValueError(
                f"Question changed: {question_id}"
            )

        if (
            before.get("status") != "success"
            or after.get("status") != "success"
        ):
            raise ValueError(
                f"Evaluation failed: {question_id}"
            )


def compare_quality(baseline, improved):

    rows = []

    for question_id in sorted(baseline):

        before = baseline[question_id]
        after = improved[question_id]

        row = {
            "id": question_id,
            "question": before["question"],
            "baseline_answer": before["answer"],
            "improved_answer": after["answer"],
        }

        for metric in METRICS:

            row[f"baseline_{metric}"] = before[metric]
            row[f"improved_{metric}"] = after[metric]

            row[f"delta_{metric}"] = round(
                after[metric] - before[metric],
                3,
            )

        delta = row["delta_overall_score"]

        if delta > 0:
            row["status"] = "improved"

        elif delta < 0:
            row["status"] = "regressed"

        else:
            row["status"] = "unchanged"

        rows.append(row)

    return pd.DataFrame(rows)


def generation_statistics(records):

    successful = [
        item for item in records
        if "error" not in item
    ]

    return {
        "total_questions": len(records),
        "successful": len(successful),
        "failed": len(records) - len(successful),

        "average_latency_seconds": round(
            mean(
                item["elapsed_seconds"]
                for item in successful
            ),
            3,
        ),

        "total_retries": sum(
            item.get("retries", 0)
            for item in successful
        ),

        "missing_retrieval_sources": [
            item["id"]
            for item in successful
            if item.get("answerable") is True
            and not item.get("sources")
        ],
    }


def main():

    baseline = index_records(
        load_json("baseline_evaluation.json")
    )

    improved = index_records(
        load_json("improved_evaluation.json")
    )

    validate_records(baseline, improved)

    comparison = compare_quality(
        baseline,
        improved,
    )

    baseline_summary = load_json(
        "baseline_summary.json"
    )

    improved_summary = load_json(
        "improved_summary.json"
    )

    baseline_responses = load_json(
        "baseline_responses.json"
    )

    improved_responses = load_json(
        "improved_responses.json"
    )

    quality_before = baseline_summary[
        "quality_percentage"
    ]

    quality_after = improved_summary[
        "quality_percentage"
    ]

    baseline_stats = generation_statistics(
        baseline_responses
    )

    improved_stats = generation_statistics(
        improved_responses
    )

    report = {
        "baseline_quality": quality_before,
        "improved_quality": quality_after,

        "quality_improvement_pp": round(
            quality_after - quality_before,
            2,
        ),

        "relative_quality_improvement_percent": round(
            (quality_after - quality_before)
            / quality_before * 100,
            2,
        ),

        "improved_questions": int(
            (comparison["status"] == "improved").sum()
        ),

        "unchanged_questions": int(
            (comparison["status"] == "unchanged").sum()
        ),

        "regressed_questions": int(
            (comparison["status"] == "regressed").sum()
        ),

        "baseline_generation": baseline_stats,
        "improved_generation": improved_stats,

        "metric_comparison": {},
    }

    for metric in METRICS:

        before = comparison[
            f"baseline_{metric}"
        ].mean()

        after = comparison[
            f"improved_{metric}"
        ].mean()

        report["metric_comparison"][metric] = {
            "baseline": round(float(before), 3),
            "improved": round(float(after), 3),
            "delta": round(float(after - before), 3),
        }

    csv_path = (
        RESULTS_DIR / "regression_comparison.csv"
    )

    json_path = (
        RESULTS_DIR / "regression_summary.json"
    )

    comparison.to_csv(
        csv_path,
        index=False,
        encoding="utf-8-sig",
    )

    with open(
        json_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("========== REGRESSION REPORT ==========")

    print(
        comparison[
            [
                "id",
                "baseline_overall_score",
                "improved_overall_score",
                "delta_overall_score",
                "status",
            ]
        ].to_string(index=False)
    )

    print("\n========== SUMMARY ==========")

    print(json.dumps(report, indent=4))

    print("\nCSV report:", csv_path)
    print("JSON report:", json_path)


if __name__ == "__main__":
    main()

