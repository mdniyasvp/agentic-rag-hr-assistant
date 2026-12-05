
import statistics
import time

from src.config import VECTOR_STORE
from src.retrieval.retriever import load_vector_store


QUERIES = [
    "How many annual paid leave days do employees receive?",
    "What is the sick leave entitlement?",
    "How many days in advance must employees request annual leave?",
    "Can unused annual leave be carried forward?",
    "What is the maternity leave policy?",
]

K = 3
WARMUP_RUNS = 1
BENCHMARK_RUNS = 10


def percentile(values, percentile_value):
    sorted_values = sorted(values)
    index = max(
        0,
        min(
            len(sorted_values) - 1,
            int((percentile_value / 100) * len(sorted_values) + 0.999999) - 1,
        ),
    )
    return sorted_values[index]


def main():
    print(f"Vector store: {VECTOR_STORE}")
    print("Loading vector store...")

    vector_store = load_vector_store()

    all_latencies = []

    for query in QUERIES:
        # Warm-up: exclude the first request from measurements.
        for _ in range(WARMUP_RUNS):
            vector_store.similarity_search_with_score(query, k=K)

        latencies = []
        results = []

        for _ in range(BENCHMARK_RUNS):
            start = time.perf_counter()

            results = vector_store.similarity_search_with_score(
                query,
                k=K,
            )

            elapsed_ms = (time.perf_counter() - start) * 1000
            latencies.append(elapsed_ms)

        all_latencies.extend(latencies)

        top_source = (
            results[0][0].metadata.get("source", "Unknown")
            if results
            else "No results"
        )

        print(f"\nQuery: {query}")
        print(f"Results returned: {len(results)}")
        print(f"Top source: {top_source}")
        print(f"Average latency: {statistics.mean(latencies):.2f} ms")
        print(f"P50 latency: {statistics.median(latencies):.2f} ms")
        print(f"P95 latency: {percentile(latencies, 95):.2f} ms")

    print("\n========== OVERALL RESULTS ==========")
    print(f"Backend: {VECTOR_STORE}")
    print(f"Total measured requests: {len(all_latencies)}")
    print(f"Average latency: {statistics.mean(all_latencies):.2f} ms")
    print(f"P50 latency: {statistics.median(all_latencies):.2f} ms")
    print(f"P95 latency: {percentile(all_latencies, 95):.2f} ms")


if __name__ == "__main__":
    main()
