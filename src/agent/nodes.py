from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from src.retrieval.retriever import retrieve_documents


llm = ChatOllama(model="qwen2.5:3b", temperature=0,)


def analyze_query(state: dict) -> dict:
    """Determine whether the question requires HR document retrieval."""

    question = state["question"]

    prompt = ChatPromptTemplate.from_template(
        """
        You are a query classifier for a company HR assistant.

        Your task is to decide whether the question needs
        information from company HR policies or employee records.

        Answer YES if the question is about:
        - Annual leave, sick leave, or casual leave
        - Leave balances, leave history, or leave approval
        - Maternity or paternity leave
        - Company HR rules, benefits, or policies

        Answer NO only if the question is unrelated to
        company HR information.

        Examples:

        Question: How many annual leave days do employees receive?
        Answer: YES

        Question: What is the company's sick leave policy?
        Answer: YES

        Question: Can employees carry forward unused annual leave?
        Answer: YES

        Question: What is the capital of France?
        Answer: NO

        Question: Explain Python decorators.
        Answer: NO

        Now classify this question.

        Question: {question}

        Return exactly one word: YES or NO.
        Answer:
        """
    )

    response = llm.invoke(
        prompt.format_messages(question=question)
    )

    decision = response.content.strip().upper()

    requires_retrieval = decision.startswith("YES")

    print("\n--- QUERY ANALYSIS ---")
    print("Question:", question)
    print("Raw LLM response:", repr(response.content))
    print("Retrieval required:", requires_retrieval)

    return {"requires_retrieval": requires_retrieval}

def retrieve(state: dict) -> dict:
    """Retrieve relevant HR documents from ChromaDB."""

    question = state["question"]
    results = retrieve_documents(question, k=3)
    documents = [
        document
        for document, score in results
    ]

    print("\n--- RETRIEVAL ---")
    print("Documents retrieved:", len(documents))

    return {"documents": documents}

def evaluate_documents(state: dict) -> dict:
    """Evaluate whether retrieved documents are relevant."""

    question = state["question"]
    documents = state["documents"]

    context = "\n\n".join(
        document.page_content
        for document in documents
    )

    prompt = ChatPromptTemplate.from_template(
        """
        Evaluate whether the following context contains information useful for 	answering the question.
        Answer only YES or NO.
        Question: {question}

        Context: {context}
        """
    )

    response = llm.invoke(
        prompt.format_messages(
            question=question,
            context=context,
        )
    )

    is_relevant = (
        response.content.strip().upper().startswith("YES")
    )

    print("\n--- DOCUMENT EVALUATION ---")
    print("Documents relevant:", is_relevant)

    return {"is_relevant": is_relevant}

def rewrite_query(state: dict) -> dict:
    """Rewrite the original question for better retrieval."""

    question = state["question"]
    prompt = ChatPromptTemplate.from_template(
        """
        Rewrite this question into a clearer search query
        for retrieving information from HR policy documents.
        Return only the rewritten question.
        Original question:
        {question}
        """
    )

    response = llm.invoke(prompt.format_messages(question=question))

    rewritten_question = response.content.strip()

    print("\n--- QUERY REWRITING ---")
    print("Original:", question)
    print("Rewritten:", rewritten_question)

    return {
        "question": rewritten_question,
        "retry_count": state["retry_count"] + 1,
    }



def generate(state: dict) -> dict:
    """Generate an answer using retrieved HR documents."""

    question = state["original_question"]
    documents = state["documents"]

    context = "\n\n".join(
        document.page_content
        for document in documents
    )

    # Extract unique source filenames.
    sources = sorted({
        document.metadata.get("source", "Unknown source")
        for document in documents
    })

    prompt = ChatPromptTemplate.from_template(
        """
        You are an HR policy assistant.

        Answer the question using ONLY the context below.

        If the answer is unavailable, say:
        I could not find this information in the HR policy.

        Do not invent policies or information.

        Context:
        {context}

        Question:
        {question}

        Answer:
        """
    )

    response = llm.invoke(
        prompt.format_messages(
            question=question,
            context=context,
        )
    )

    print("\n--- ANSWER GENERATION ---")
    print("Sources:", sources)

    return {
        "generation": response.content,
        "sources": sources,
    }



def general_answer(state: dict) -> dict:
    """Answer general questions without retrieving HR documents."""

    question = state["original_question"]

    prompt = ChatPromptTemplate.from_template(
        """
        You are a helpful AI assistant.

        Answer the user's general question clearly and accurately.
        Do not pretend to know company-specific HR policies.

        Question: {question}

        Answer:
        """
    )

    response = llm.invoke(
        prompt.format_messages(question=question)
    )

    print("\n--- GENERAL ANSWER ---")

    return {
        "generation": response.content,
        "sources": [],
    }

def no_relevant_documents(state: dict) -> dict:
    """Return a safe fallback when retrieval fails."""

    return {
        "generation": (
            "I could not find sufficiently relevant information "
            "in the HR policy documents to answer your question. "
            "Please contact HR for clarification."
        ),
        "sources": [],
    }