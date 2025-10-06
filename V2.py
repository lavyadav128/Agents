import streamlit as st
import os
import pymysql
import subprocess
from pathlib import Path
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
import chromadb

# -------------------- TinyLLaMA via Ollama CLI --------------------
class TinyLlamaWrapper:
    def __init__(self, model_name: str = "tinyllama"):
        self.model_name = model_name

    def generate_answer(self, context: str, question: str) -> str:
        prompt = (
            f"STRICT INSTRUCTION: You must answer ONLY based on the context provided below. "
            f"Do NOT use any knowledge outside of this context. "
            f"Do NOT add information that is not explicitly stated in the context. "
            f"Do NOT make inferences beyond what is directly written. "
            f"If the answer is not in the context, respond EXACTLY with: 'I cannot answer this question based on the provided context.'\n\n"
            f"CONTEXT (This is your ONLY source of information):\n"
            f"---START CONTEXT---\n"
            f"{context}\n"
            f"---END CONTEXT---\n\n"
            f"QUESTION: {question}\n\n"
            f"ANSWER (using ONLY the information between START CONTEXT and END CONTEXT):"
        )
        try:
            result = subprocess.run(
                ["ollama", "run", self.model_name, prompt],
                capture_output=True,
                text=True,
                timeout=30
            )
            output = result.stdout.strip()
            if not output:
                output = result.stderr.strip() or "No response from TinyLLaMA"
            return output
        except subprocess.TimeoutExpired:
            return "Error: TinyLLaMA request timed out"
        except Exception as e:
            return f"Error calling TinyLLaMA: {e}"

# -------------------- Configuration --------------------
@st.cache_resource
def initialize_resources():
    embedding_model = HuggingFaceEmbeddings(
        model_name="english\models\embedder",
        model_kwargs={"device": "cpu"}
    )
    chroma_client = chromadb.Client()
    collection = chroma_client.get_or_create_collection("documents_collection")
    return embedding_model, collection

embedding_model, collection = initialize_resources()

# -------------------- MariaDB --------------------
def get_db_connection():
    return pymysql.connect(
        host="localhost",
        user="root",
        password="1234",
        database="db"
    )

def insert_metadata(source, full_content):
    try:
        conn = get_db_connection()
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO DOCUMENTS (source, full_content) VALUES (%s, %s)",
                (source, full_content)
            )
        conn.commit()
    except Exception as e:
        st.error(f"Database error: {e}")
    finally:
        conn.close()

# -------------------- Document Processing --------------------
from docx import Document

def extract_text_from_file(file_path=None, uploaded_file=None):
    """Extract text from PDF, TXT, or DOCX"""
    try:
        if uploaded_file:
            if uploaded_file.type == "application/pdf":
                pdf = PdfReader(uploaded_file)
                return "\n".join(page.extract_text() or "" for page in pdf.pages)
            elif uploaded_file.type in ["text/plain", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"]:
                # DOCX
                if uploaded_file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
                    doc = Document(uploaded_file)
                    return "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
                # TXT
                return uploaded_file.read().decode("utf-8")

        elif file_path:
            if file_path.endswith(".pdf"):
                with open(file_path, "rb") as f:
                    pdf = PdfReader(f)
                    return "\n".join(page.extract_text() or "" for page in pdf.pages)
            elif file_path.endswith(".docx"):
                doc = Document(file_path)
                return "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
            else:
                with open(file_path, "r", encoding="utf-8") as f:
                    return f.read()

    except Exception as e:
        st.error(f"Error extracting text: {e}")
        return None


def chunk_and_store(text, source):
    """Chunk text and store in both Chroma and MariaDB"""
    if not text or not text.strip():
        st.warning(f"No text content found in {source}")
        return False
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = splitter.split_text(text)
    
    if not chunks:
        st.warning(f"No chunks created from {source}")
        return False

    try:
        # Generate embeddings
        embeddings = embedding_model.embed_documents(chunks)

        # Store in Chroma with unique IDs
        doc_id_base = f"{source}_{hash(text)}"
        for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            collection.add(
                ids=[f"{doc_id_base}_{i}"],
                metadatas=[{"source": source, "chunk_index": i}],
                documents=[chunk],
                embeddings=[emb]
            )

        # Store full content in MariaDB
        insert_metadata(source, text)
        return True
    except Exception as e:
        st.error(f"Error storing {source}: {e}")
        return False

def process_documents_folder(folder_path='Doc1.docx'):
    """Process all PDF and TXT files in a folder"""
    folder = Path(folder_path)
    if not folder.exists():
        st.error(f"Folder does not exist: {folder_path}")
        return 0
    
    supported_extensions = {".pdf", ".txt"}
    files = [f for f in folder.iterdir() if f.suffix.lower() in supported_extensions]
    
    if not files:
        st.warning(f"No PDF or TXT files found in {folder_path}")
        return 0
    
    success_count = 0
    progress_bar = st.progress(0)
    
    for idx, file_path in enumerate(files):
        st.info(f"Processing: {file_path.name}")
        text = extract_text_from_file(file_path=str(file_path))
        if text and chunk_and_store(text, file_path.name):
            success_count += 1
        progress_bar.progress((idx + 1) / len(files))
    
    return success_count

# -------------------- Query --------------------
def query_docs(question, top_k=3, use_llama=False, tiny_llama=None):
    """Query documents and optionally generate answer with TinyLLaMA"""
    try:
        # Embed query
        q_emb = embedding_model.embed_query(question)
        
        # Retrieve top-k relevant chunks from Chroma
        results = collection.query(
            query_embeddings=[q_emb],
            n_results=top_k,
            include=["documents", "metadatas"]
        )
        
        if not results or not results['documents'] or not results['documents'][0]:
            return {
                "chunks": [],
                "sources": [],
                "answer": "No relevant information found in the document database.",
                "context": ""
            }
        
        top_chunks = results['documents'][0]
        sources = [m.get('source', 'Unknown') for m in results['metadatas'][0]]
        context_text = "\n\n".join([f"[Chunk {i+1}]: {chunk}" for i, chunk in enumerate(top_chunks)])
        
        # Generate answer if TinyLLaMA is enabled
        answer = None
        if use_llama and tiny_llama:
            answer = tiny_llama.generate_answer(context_text, question)
        
        return {
            "chunks": top_chunks,
            "sources": sources,
            "answer": answer,
            "context": context_text
        }
    except Exception as e:
        st.error(f"Query error: {e}")
        return {
            "chunks": [],
            "sources": [],
            "answer": f"Error during query: {e}",
            "context": ""
        }

# -------------------- Streamlit UI --------------------
st.set_page_config(page_title="Document QA System", page_icon="📚", layout="wide")
st.title("📚 Hybrid Document QA System with TinyLLaMA")

# Sidebar for configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    use_llama = st.checkbox("Enable TinyLLaMA Model", value=False, help="Use Ollama to generate answers from retrieved chunks")
    top_k = st.slider("Number of chunks to retrieve", min_value=1, max_value=10, value=3)
    show_chunks = st.checkbox("Show retrieved chunks", value=True)
    
    if use_llama:
        st.info("🦙 TinyLLaMA will answer STRICTLY based on retrieved chunks only")

# Initialize TinyLLaMA if enabled
tiny_llama = None
if use_llama:
    try:
        tiny_llama = TinyLlamaWrapper(model_name="tinyllama")
        st.sidebar.success("✅ TinyLLaMA initialized")
    except Exception as e:
        st.sidebar.error(f"❌ TinyLLaMA initialization failed: {e}")
        use_llama = False

# Document upload section
st.header("📤 Document Upload")
col1, col2 = st.columns(2)

with col1:
    st.subheader("Upload Single File")
    uploaded_file = st.file_uploader("Upload a PDF or TXT file", type=["pdf", "txt", 'docx'])
    if uploaded_file:
        with st.spinner(f"Processing {uploaded_file.name}..."):
            text = extract_text_from_file(uploaded_file=uploaded_file)
            if text and chunk_and_store(text, uploaded_file.name):
                st.success(f"✅ {uploaded_file.name} processed and stored!")
            else:
                st.error(f"❌ Failed to process {uploaded_file.name}")

with col2:
    st.subheader("Batch Process Folder")
    folder_path = st.text_input("Enter folder path (e.g., ./documents)", placeholder="./documents")
    if st.button("Process Folder") and folder_path:
        with st.spinner(f"Processing documents from {folder_path}..."):
            count = process_documents_folder(folder_path)
            if count > 0:
                st.success(f"✅ Successfully processed {count} documents!")
            else:
                st.error("❌ No documents were processed")

# Query section
st.header("💬 Ask Questions")
query = st.text_input("Enter your question:", placeholder="What is this document about?")

if st.button("🔍 Search", type="primary") and query:
    with st.spinner("Searching and generating answer..."):
        result = query_docs(query, top_k=top_k, use_llama=use_llama, tiny_llama=tiny_llama)
        
        if result["chunks"]:
            # Show answer
            if use_llama and result["answer"]:
                st.subheader("🤖 TinyLLaMA Answer")
                st.info(result["answer"])
            elif not use_llama:
                st.info("💡 Enable TinyLLaMA in the sidebar to generate answers from chunks")
            
            # Show chunks if enabled
            if show_chunks:
                st.subheader("📄 Retrieved Chunks")
                for i, chunk in enumerate(result["chunks"], 1):
                    with st.expander(f"Chunk {i} - Source: {result['sources'][i-1] if i-1 < len(result['sources']) else 'Unknown'}"):
                        st.write(chunk)
            
            # Show sources
            if result["sources"]:
                st.subheader("📚 Sources")
                st.write(", ".join(set(result["sources"])))
        else:
            st.warning(result["answer"] if result["answer"] else "No relevant information found.")

# Footer
st.divider()
st.caption("Powered by TinyLLaMA (via Ollama), ChromaDB, and HuggingFace Embeddings")