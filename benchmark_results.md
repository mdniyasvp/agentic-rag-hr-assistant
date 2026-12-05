
# Vector Database Benchmark: ChromaDB vs Pinecone

## 1. Objective

Compare the retrieval latency and retrieval quality of ChromaDB
and Pinecone after migrating the Agentic RAG HR Assistant to
support both vector database backends.

## 2. Benchmark Environment

- Embedding model: sentence-transformers/all-MiniLM-L6-v2
- Embedding dimension: 384
- Similarity metric: Cosine
- Top-K: 3
- Test queries: 5
- Warm-up requests per query: 1
- Measured requests per query: 10
- Total measured requests per backend: 50
- Retrieval method: similarity_search_with_score()
- Dataset: HR leave policy document

## 3. Latency Results

| Metric | ChromaDB | Pinecone |
|---|---:|---:|
| Average latency | 12.17 ms | 287.00 ms |
| P50 latency | 12.07 ms | 274.46 ms |
| P95 latency | 14.11 ms | 328.54 ms |
| Measured requests | 50 | 50 |

ChromaDB was approximately 23.6 times faster in this benchmark.

## 4. Query-wise Average Latency

| Query | ChromaDB | Pinecone |
|---|---:|---:|
| Annual leave entitlement | 12.50 ms | 315.34 ms |
| Sick leave entitlement | 11.45 ms | 285.37 ms |
| Advance notice | 13.22 ms | 279.46 ms |
| Leave carry-forward | 11.80 ms | 275.39 ms |
| Maternity leave | 11.89 ms | 279.46 ms |

## 5. Retrieval Quality

Five HR policy questions were used to compare the top-three
retrieved results.

| Query | ChromaDB relevant rank | Pinecone relevant rank |
|---|---:|---:|
| Annual leave entitlement | 1 | 1 |
| Sick leave entitlement | 1 | 1 |
| Advance notice | 1 | 1 |
| Leave carry-forward | 2 | 2 |
| Maternity leave | 2 | 2 |

- Hit Rate@1: 60% for both backends.
- Hit Rate@3: 100% for both backends.

These measurements use five queries and are not a comprehensive
retrieval evaluation.

## 6. Observations

- Both databases successfully retrieved relevant HR policy chunks.
- ChromaDB had significantly lower measured latency.
- Pinecone introduced network communication overhead because it
  is accessed as a managed cloud service.
- The raw similarity scores are not directly comparable because
  the backends expose different score interpretations.
- Retrieval quality was equivalent for the five tested queries.

## 7. Limitations

- The dataset is small and contains a limited number of chunks.
- Only five test queries were evaluated.
- Latency measurements include query embedding and retrieval.
- Results may vary with network conditions, index configuration,
  dataset size, and infrastructure.
- The benchmark does not establish performance at production scale.

## 8. Conclusion

The migration successfully integrated Pinecone into the existing
Agentic RAG architecture while preserving ChromaDB as an alternative
backend.

ChromaDB performed better in this small local benchmark, while
Pinecone provides a managed cloud vector database option.

The application can switch between the two backends using the
VECTOR_STORE environment variable without changing the LangGraph
retrieval workflow.
