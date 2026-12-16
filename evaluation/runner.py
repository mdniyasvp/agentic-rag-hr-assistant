
import argparse
import json
import time

from contextlib import redirect_stdout
from pathlib import Path

from src.agent.graph import build_graph


ROOT_DIR = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    ROOT_DIR
    / "evaluation"
    / "datasets"
    / "hr_evaluation.json"
)

RESULTS_DIR = (
    ROOT_DIR
    / "evaluation"
    / "results"
)


def create_initial_state(question: str) -> dict:

    return {
        "original_question": question,
        "question": question,
        "documents": [],
        "sources": [],
        "generation": "",
        "retry_count": 0,
        "is_relevant": False,
        "requires_retrieval": False,
    }


def main(version: str):

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        RESULTS_DIR / f"{version}_responses.json"
    )

    log_path = (
        RESULTS_DIR / f"{version}_run.log"
    )

    # Protect existing evaluation results.
    for path in [output_path, log_path]:

        if path.exists():
            raise FileExistsError(
                f"Existing evaluation file: {path}. "
                "Refusing to overwrite."
            )

    with open(
        DATASET_PATH,
        encoding="utf-8",
    ) as file:
        dataset = json.load(file)

    print("Benchmark version:", version)
    print("Evaluation questions:", len(dataset))

    agent = build_graph()
    results = []

    total_start = time.perf_counter()

    with open(
        log_path,
        "w",
        encoding="utf-8",
    ) as log_file:

        for index, item in enumerate(
            dataset,
            start=1,
        ):

            question = item["question"]

            print(
                f"\n[{index}/{len(dataset)}] "
                f"{item['id']}: {question}"
            )

            initial_state = create_initial_state(
                question
            )

            start_time = time.perf_counter()

            try:

                with redirect_stdout(log_file):

                    final_state = agent.invoke(
                        initial_state
                    )

                elapsed_time = (
                    time.perf_counter() - start_time
                )

                documents = final_state.get(
                    "documents",
                    [],
                )

                context = "\n\n".join(
                    document.page_content
                    for document in documents
                )

                sources = sorted({
                    document.metadata.get(
                        "source",
                        "Unknown",
                    )
                    for document in documents
                })

                record = {
                    "id": item["id"],
                    "category": item["category"],
                    "question": question,
                    "answer": final_state.get(
                        "generation",
                        "",
                    ),
                    "context": context,
                    "sources": sources,
                    "retries": final_state.get(
                        "retry_count",
                        0,
                    ),
                    "elapsed_seconds": round(
                        elapsed_time,
                        3,
                    ),
                    "answerable": item["answerable"],
                    "reference_answer": item[
                        "reference_answer"
                    ],
                    "ground_truth": item[
                        "ground_truth"
                    ],
                }

                results.append(record)

                print("Answer:", record["answer"])
                print("Sources:", sources)
                print("Retries:", record["retries"])
                print(
                    "Time:",
                    record["elapsed_seconds"],
                    "seconds",
                )

            except Exception as error:

                elapsed_time = (
                    time.perf_counter() - start_time
                )

                results.append({
                    "id": item["id"],
                    "question": question,
                    "error": str(error),
                    "elapsed_seconds": round(
                        elapsed_time,
                        3,
                    ),
                })

                print("ERROR:", error)

            with open(
                output_path,
                "w",
                encoding="utf-8",
            ) as output_file:

                json.dump(
                    results,
                    output_file,
                    indent=4,
                    ensure_ascii=False,
                )

    successful = sum(
        "error" not in item
        for item in results
    )

    total_retries = sum(
        item.get("retries", 0)
        for item in results
        if "error" not in item
    )

    total_elapsed = (
        time.perf_counter() - total_start
    )

    print("\n========== BENCHMARK SUMMARY ==========")

    print("Version:", version)
    print("Total questions:", len(dataset))
    print("Successful:", successful)
    print("Failed:", len(dataset) - successful)
    print("Total retries:", total_retries)

    print(
        "Total time:",
        round(total_elapsed, 3),
        "seconds",
    )

    print("Results:", output_path)
    print("Agent logs:", log_path)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Run HR assistant benchmark"
    )

    parser.add_argument(
        "--version",
        choices=["baseline", "improved", "final"],
        required=True,
    )

    args = parser.parse_args()

    main(args.version)
