
import json
from pathlib import Path


RESULTS_DIR = (
    Path(__file__).resolve().parents[1]
    / "evaluation"
    / "results"
)

METRICS = [
    "correctness",
    "relevance",
    "completeness",
    "faithfulness",
]


def load_json(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def main():

    responses = load_json(
        RESULTS_DIR / "baseline_responses.json"
    )

    evaluations = load_json(
        RESULTS_DIR / "baseline_evaluation.json"
    )

    response_map = {
        item["id"]: item
        for item in responses
    }

    flagged = [
        item for item in evaluations
        if item["status"] == "success"
        and any(
            item[metric] <= 2
            for metric in METRICS
        )
    ]

    flagged.sort(
        key=lambda item: item["overall_score"]
    )

    print("========== ERROR ANALYSIS ==========")
    print("Flagged responses:", len(flagged))

    for item in flagged:

        record = response_map[item["id"]]

        print("\n" + "=" * 70)

        print("ID:", item["id"])
        print("Question:", record["question"])
        print("Answerable:", record["answerable"])

        print("\nGenerated answer:")
        print(record["answer"])

        print("\nReference answer:")
        print(record["reference_answer"])

        print("\nGround truth:")
        print(record["ground_truth"])

        print("\nRetrieved context:")
        print(
            record.get("context")
            or "NO CONTEXT RETRIEVED"
        )

        print("\nSources:", record.get("sources", []))
        print("Retries:", record.get("retries", 0))

        print("\nMetric scores:")

        for metric in METRICS:
            print(
                f"{metric}: {item[metric]}/5"
            )

        print("\nJudge explanation:")
        print(item["explanation"])

        print(
            "\nOverall score:",
            item["overall_score"],
        )


if __name__ == "__main__":
    main()
