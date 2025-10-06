import uuid
import numpy as np
import os
import chromadb
from sentence_transformers import SentenceTransformer

CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "local_doc_collection"
SIMILARITY_THRESHOLD = 0.5
MODEL_PATH = "models/embedder"

# ✅ Embedding model
if not os.path.exists(MODEL_PATH):
    print("Downloading embedding model...")
    embedder = SentenceTransformer("sentence-transformers/paraphrase-MiniLM-L3-v2")
    embedder.save(MODEL_PATH)
else:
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
    embeddings = embed_texts(chunks)
    ids = [str(uuid.uuid4()) for _ in chunks]
    metadatas = [{"source": file_path, "chunk": i} for i in range(len(chunks))]
    collection.add(documents=chunks, embeddings=embeddings.tolist(), ids=ids, metadatas=metadatas)
    return len(chunks)

def search_similar_chunks(query, collection, top_k=3):
    query_emb = embed_texts([query])[0]
    results = collection.query(query_embeddings=[query_emb.tolist()],
                               n_results=top_k,
                               include=["documents", "distances", "metadatas"])
    docs = results["documents"][0]
    distances = results["distances"][0]
    sims = 1 - np.array(distances)
    retrieved = [{"text": doc, "score": sim} for doc, sim in zip(docs, sims)]
    in_context = len(retrieved) > 0 and max(sims) >= SIMILARITY_THRESHOLD
    return in_context, retrieved
