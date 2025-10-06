from llama_cpp import Llama
import os 
from prompts import build_prompt

# ✅ Use a small, quantized model (much faster than 7B Mistral)
MODEL_PATH = "models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"

def load_llama_model():
    """Load llama.cpp model with optimized params for speed"""
    llm = Llama(
        model_path=MODEL_PATH,
        temperature=0.0,   # ensures deterministic output
        top_p=1,
        repeat_penalty=1.1,
        n_ctx=1024,                  # smaller context = faster
        n_threads=os.cpu_count(),    # use all CPU threads
        n_batch=512                  # larger batch size for speed
    )
    _ = llm("Hello", max_tokens=1)   # warmup
    return llm

def run_llm_strict(llm: Llama, context: str, question: str, max_tokens: int = 300):
    """Strict QA style (Ollama-like) with streaming output"""
    if not context.strip():
        yield "I cannot answer this question based on the provided context."
        return

    prompt = build_prompt(question, context)

    output = ""
    for chunk in llm(prompt=prompt, max_tokens=max_tokens, stream=True, stop=["</s>"]):
        token = chunk["choices"][0]["text"]
        output += token
        yield token
