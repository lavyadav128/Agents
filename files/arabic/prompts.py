def build_prompt(question: str, context_chunks, in_context: bool) -> str:
    if not in_context or not context_chunks:
        return (
            "You are a helpful document assistant. "
            "Answer the question based on your general knowledge. "
            "If the question is not related to documents, say: \"I don't know\". "
            "Keep the answer brief and helpful."
        )

    # Join context chunks into a single string
    context_text = "\n\n".join(
        [f"{i+1}. {chunk['text']}" for i, chunk in enumerate(context_chunks)]
    )

    prompt = f"""
You are a document assistant.

Instructions (follow them carefully):
1. Use only the provided document texts for your answer.
2. Do not add any external knowledge.
3. If you don't find an appropriate answer in the texts, say: "I don't know".
4. Keep the answer short, direct, and factual.

Available texts:
{context_text}

Question: {question}

Answer:
"""
    return prompt