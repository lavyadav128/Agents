import os
from sentence_transformers import SentenceTransformer
import requests
import sys

def download_models():
    """Download required models if they don't exist"""
    
    # Create models directory
    os.makedirs("models", exist_ok=True)
    
    # Download embedding model
    embedder_path = "models/embedder"
    if not os.path.exists(embedder_path):
        print("📥 Downloading embedding model...")
        try:
            model = SentenceTransformer("sentence-transformers/paraphrase-MiniLM-L3-v2")
            model.save(embedder_path)
            print("✅ Embedding model downloaded successfully")
        except Exception as e:
            print(f"❌ Failed to download embedding model: {e}")
            return False
    
    # Check LLM model
    llm_path = "models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"
    if not os.path.exists(llm_path):
        print("\n❌ LLM model not found!")
        print("Please download TinyLlama model manually:")
        print("URL: https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf")
        print(f"Save it to: {llm_path}")
        print("\nOr use this command to download it (requires wget):")
        print("wget https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf -O models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf")
        return False
    else:
        print("✅ LLM model found")
    
    return True

def main():
    print("🔧 Setting up Arabic Document Chatbot...")
    print("=" * 50)
    
    success = download_models()
    
    print("=" * 50)
    if success:
        print("✅ Setup completed successfully!")
        print("\n🚀 To run the application:")
        print("   streamlit run main.py")
    else:
        print("❌ Setup incomplete. Please check the errors above.")
        sys.exit(1)

if __name__ == "__main__":
    main()