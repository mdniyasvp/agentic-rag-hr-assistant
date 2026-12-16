
import json
import time
from pathlib import Path

from src.agent.graph import build_graph
from evaluation.runner import create_initial_state


ROOT_DIR = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    ROOT_DIR
    / "evaluation"
    / "datasets"
    / "hr_evaluation.json"
)

TARGET_IDS = {
    "Q05",
    "Q06",
    "Q08",
    "Q10",
    "Q12",
    "Q13",
    "Q15",
}


def main():

    with open(DATASET_PATH, encoding="utf-8") as file:
        dataset = json.load(file)

    selected = [
        item for item in dataset
        if item["id"] in TARGET_IDS
    ]

    agent = build_graph()

    print("========== TARGETED SMOKE TEST ==========")
    print("Questions:", len(selected))

    for item in selected:

        print("\n" + "=" * 60)
        print("ID:", item["id"])
        print("Question:", item["question"])

        start = time.perf_counter()

        result = agent.invoke(
            create_initial_state(item["question"])
        )

        elapsed = time.perf_counter() - start

        print("\nGenerated answer:")
        print(result["generation"])

        print("\nExpected answer:")
        print(item["reference_answer"])

        print("\nRelevant:", result["is_relevant"])
        print("Retries:", result["retry_count"])
        print("Sources:", result["sources"])
        print("Latency:", round(elapsed, 3), "seconds")

    print("\n========== SMOKE TEST COMPLETED ==========")


if __name__ == "__main__":
    main()