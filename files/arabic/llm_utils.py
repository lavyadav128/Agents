from llama_cpp import Llama
import os

# ⚡ Optimized params for CPU
MODEL_PATH = "models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"

def load_llama_model(n_threads: int = None):
    if n_threads is None:
        n_threads = os.cpu_count()
    
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"LLM model not found at {MODEL_PATH}. Please download it first.")
    
    llm = Llama(
        model_path=MODEL_PATH,
        n_ctx=900,         # smaller context = faster
        n_threads=n_threads,
        n_batch=512,       # balance RAM & speed
        verbose=False
    )
    # warm up so first real question is faster
    _ = llm("مرحبا", max_tokens=1)
    return llm

def run_llm_stream(llm: Llama, prompt: str, max_tokens: int = 300):
    """Stream tokens for faster feeling response"""
    output = ""
    try:
        for chunk in llm(prompt=prompt, max_tokens=max_tokens, stream=True, stop=["</s>", "\n\n"]):
            token = chunk["choices"][0]["text"]
            output += token
            yield token
    except Exception as e:
        print(f"LLM generation error: {e}")
        yield "عذرًا، حدث خطأ في توليد الإجابة."