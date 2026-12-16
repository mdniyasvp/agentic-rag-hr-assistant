
import json
from pathlib import Path

import pandas as pd

from evaluation.compare import (
    index_records,
    validate_records,
    compare_quality,
    generation_statistics,
)


ROOT_DIR = Path(__file__).resolve().parents[1]

RESULTS_DIR = ROOT_DIR / "evaluation" / "results"

VERSIONS = ["baseline", "improved", "final"]

METRICS = [
    "correctness",
    "relevance",
    "completeness",
    "faithfulness",
    "overall_score",
]


def load_json(filename):

    with open(
        RESULTS_DIR / filename,
        encoding="utf-8",
    ) as file:

        return json.load(file)


def main():

    summaries = {}
    evaluations = {}
    responses = {}
    rows = []

    for version in VERSIONS:

        summaries[version] = load_json(
            f"{version}_summary.json"
        )

        evaluations[version] = index_records(
            load_json(
                f"{version}_evaluation.json"
            )
        )

        responses[version] = load_json(
            f"{version}_responses.json"
        )

        stats = generation_statistics(
            responses[version]
        )

        summary = summaries[version]

        rows.append({
            "version": version,
            "quality_percentage":
                summary["quality_percentage"],
            "correctness":
                summary["average_correctness"],
            "relevance":
                summary["average_relevance"],
            "completeness":
                summary["average_completeness"],
            "faithfulness":
                summary["average_faithfulness"],
            "overall_score":
                summary["overall_score"],
            "successful":
                stats["successful"],
            "failed":
                stats["failed"],
            "low_quality_answers":
                summary["low_quality_answers"],
            "average_latency_seconds":
                stats["average_latency_seconds"],
            "total_retries":
                stats["total_retries"],
            "missing_retrieval_sources":
                len(stats["missing_retrieval_sources"]),
        })

    baseline = evaluations["baseline"]
    improved = evaluations["improved"]
    final = evaluations["final"]

    validate_records(baseline, improved)
    validate_records(baseline, final)

    baseline_comparison = compare_quality(
        baseline,
        final,
    )

    improved_comparison = compare_quality(
        improved,
        final,
    )

    summary_df = pd.DataFrame(rows)

    question_rows = []

    for question_id in sorted(baseline):

        row = {
            "id": question_id,
            "question":
                baseline[question_id]["question"],
        }

        for version in VERSIONS:

            record = evaluations[version][question_id]

            row[f"{version}_answer"] = record["answer"]

            for metric in METRICS:

                row[f"{version}_{metric}"] = (
                    record[metric]
                )

        row["baseline_to_final_delta"] = round(
            final[question_id]["overall_score"]
            - baseline[question_id]["overall_score"],
            3,
        )

        row["improved_to_final_delta"] = round(
            final[question_id]["overall_score"]
            - improved[question_id]["overall_score"],
            3,
        )

        question_rows.append(row)

    question_df = pd.DataFrame(question_rows)

    baseline_quality = summaries[
        "baseline"
    ]["quality_percentage"]

    final_quality = summaries[
        "final"
    ]["quality_percentage"]

    baseline_retries = rows[0]["total_retries"]
    final_retries = rows[-1]["total_retries"]

    report = {
        "versions": rows,

        "baseline_to_final": {
            "quality_improvement_pp": round(
                final_quality - baseline_quality,
                2,
            ),
            "relative_quality_improvement_percent":
                round(
                    (
                        final_quality
                        - baseline_quality
                    ) / baseline_quality * 100,
                    2,
                ) if baseline_quality else None,

            "retry_reduction_percent": round(
                (
                    baseline_retries - final_retries
                ) / baseline_retries * 100,
                2,
            ) if baseline_retries else None,

            "improved_questions": int(
                (
                    baseline_comparison["status"]
                    == "improved"
                ).sum()
            ),

            "unchanged_questions": int(
                (
                    baseline_comparison["status"]
                    == "unchanged"
                ).sum()
            ),

            "regressed_questions": int(
                (
                    baseline_comparison["status"]
                    == "regressed"
                ).sum()
            ),
        },

        "improved_to_final": {
            "improved_questions": int(
                (
                    improved_comparison["status"]
                    == "improved"
                ).sum()
            ),

            "unchanged_questions": int(
                (
                    improved_comparison["status"]
                    == "unchanged"
                ).sum()
            ),

            "regressed_questions": int(
                (
                    improved_comparison["status"]
                    == "regressed"
                ).sum()
            ),
        },
    }

    summary_df.to_csv(
        RESULTS_DIR / "three_version_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )

    question_df.to_csv(
        RESULTS_DIR / "three_version_questions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    with open(
        RESULTS_DIR / "three_version_summary.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\n========== THREE-VERSION COMPARISON ==========")

    print(
        summary_df.to_string(index=False)
    )

    print("\n========== REGRESSION SUMMARY ==========")

    print(
        json.dumps(report, indent=4)
    )

    print("\nReports saved successfully.")


if __name__ == "__main__":

    main()
