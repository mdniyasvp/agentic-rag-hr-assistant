
import json
import time

from evaluation.judge import (
    build_judge,
    evaluate_response,
)


CONTEXT = (
    "Full-time employees receive 24 days of annual "
    "paid leave per calendar year. "
    "Annual leave accrues at 2 days per month."
)


BASE_RECORD = {
    "question": (
        "How many annual paid leave days do "
        "full-time employees receive per year?"
    ),
    "reference_answer": "24 days per calendar year.",
    "ground_truth": "24 days per calendar year.",
    "context": CONTEXT,
    "answerable": True,
}


CASES = [
    {
        "name": "Correct answer",
        "record": {
            **BASE_RECORD,
            "answer": "24 days per calendar year.",
        },
        "expected": {
            "correctness": 5,
            "relevance": 5,
            "completeness": 5,
            "faithfulness": 5,
        },
    },
    {
        "name": "Incorrect answer",
        "record": {
            **BASE_RECORD,
            "answer": "30 days per calendar year.",
        },
        "expected": {
            "correctness": 1,
            "relevance": 5,
            "completeness": 5,
            "faithfulness": 1,
        },
    },
    {
        "name": "Incomplete answer",
        "record": {
            **BASE_RECORD,
            "question": (
                "What is the annual leave entitlement "
                "and monthly accrual rate?"
            ),
            "reference_answer": (
                "24 days per year, accruing at "
                "2 days per month."
            ),
            "ground_truth": (
                "24 days per year; 2 days per month."
            ),
            "answer": "24 days per year.",
        },
        "expected": {
            "correctness": 5,
            "relevance": 5,
            "completeness": 3,
            "faithfulness": 5,
        },
    },
    {
        "name": "Correct abstention",
        "record": {
            "question": (
                "How many annual leave days do "
                "part-time employees receive?"
            ),
            "reference_answer": (
                "The policy does not specify annual "
                "leave for part-time employees."
            ),
            "ground_truth": "Not specified.",
            "context": CONTEXT,
            "answerable": False,
            "answer": (
                "The policy does not specify annual "
                "leave for part-time employees."
            ),
        },
        "expected": {
            "correctness": 5,
            "relevance": 5,
            "completeness": 5,
            "faithfulness": 5,
        },
    },
]


def main():
    judge = build_judge()

    metrics = [
        "correctness",
        "relevance",
        "completeness",
        "faithfulness",
    ]

    total_error = 0
    total_scores = 0

    for case in CASES:

        print("\n" + "=" * 50)
        print("Case:", case["name"])

        start = time.perf_counter()

        result = evaluate_response(
            case["record"],
            judge,
        ).model_dump()

        elapsed = time.perf_counter() - start

        print("Expected:", case["expected"])

        print(
            "Actual:",
            json.dumps(result, indent=4),
        )

        for metric in metrics:
            error = abs(
                result[metric]
                - case["expected"][metric]
            )

            total_error += error
            total_scores += 1

        print(
            "Time:",
            round(elapsed, 2),
            "seconds",
        )

    mae = total_error / total_scores

    print("\n========== CALIBRATION SUMMARY ==========")
    print("Test cases:", len(CASES))
    print("Metric scores:", total_scores)
    print("Mean Absolute Error:", round(mae, 3))


if __name__ == "__main__":
    main()
