def build_prompt(question: str, context_chunks) -> str:
    """Format strict prompt with retrieved chunks"""
    if not context_chunks:
        return f"QUESTION: {question}\nANSWER: I cannot answer this question based on the provided context."

    return (
        f"STRICT INSTRUCTION: You must answer ONLY based on the context below. "
        f"If the answer is not in the context, respond EXACTLY with: "
        f"'I cannot answer this question based on the provided context.'\n\n"

        f"Use CONTEXT:\n{context_chunks} to\n\n"
        f"answer the given QUESTION: {question} only no extra text,  from context  in readable format."
    )
