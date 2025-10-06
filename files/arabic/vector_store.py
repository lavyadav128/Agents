import uuid
import numpy as np
from sentence_transformers import SentenceTransformer
import chromadb
import os

CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "local_doc_collection"
SIMILARITY_THRESHOLD = 0.52

MODEL_PATH = "models/embedder"

# ✅ Check if already saved locally
if not os.path.exists(MODEL_PATH):
    print("Downloading embedding model from Hugging Face Hub...")
    embedder = SentenceTransformer("sentence-transformers/paraphrase-MiniLM-L3-v2")
    os.makedirs(MODEL_PATH, exist_ok=True)
    embedder.save(MODEL_PATH)
else:
    print("Loading embedding model from local folder...")
    embedder = SentenceTransformer(MODEL_PATH)

def embed_texts(texts):
    embs = embedder.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    norms[norms == 0] = 1e-9
    return embs / norms

def get_chroma_collection():
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        return client.get_collection(COLLECTION_NAME)
    except:
        return client.create_collection(name=COLLECTION_NAME)

def index_document(file_path, chunks, collection):
    if not chunks:
        return 0
    embeddings = embed_texts(chunks)
    ids = [str(uuid.uuid4()) for _ in chunks]
    metadatas = [{"source": file_path, "chunk": i} for i in range(len(chunks))]

    collection.add(documents=chunks, embeddings=embeddings.tolist(), ids=ids, metadatas=metadatas)
    return len(chunks)

def search_similar_chunks(query, collection, top_k=2):
    if not query or not query.strip():
        return False, []
    
    query_emb = embed_texts([query])[0]
    results = collection.query(query_embeddings=[query_emb.tolist()],
                               n_results=top_k,
                               include=["documents", "distances", "metadatas"])
    
    if not results["documents"] or not results["documents"][0]:
        return False, []
    
    docs = results["documents"][0]
    distances = results["distances"][0]

    sims = 1 - np.array(distances)
    retrieved = [{"text": doc, "score": sim} for doc, sim in zip(docs, sims)]
    in_context = len(retrieved) > 0 and max(sims) >= SIMILARITY_THRESHOLD
    return in_context, retrieved