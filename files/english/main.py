import streamlit as st
from document_loader import extract_text, clean_text
from text_utils import chunk_text
from vector_store import get_chroma_collection, index_document, search_similar_chunks
from llm_utils import load_llama_model, run_llm_strict

st.set_page_config(page_title="📚 LLaMA Document QA", layout="wide")
st.title("📚 Fast & Strict Document QA with llama.cpp")

# --------- Session State ---------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "llm_model" not in st.session_state:
    st.session_state.llm_model = load_llama_model()

if "collection" not in st.session_state:
    st.session_state.collection = get_chroma_collection()

collection = st.session_state.collection
llm = st.session_state.llm_model

# --------- File Upload ---------
uploaded_file = st.file_uploader("📤 Upload (PDF/DOCX/TXT)", type=["pdf", "docx", "txt"])
if uploaded_file:
    file_path = f"temp_{uploaded_file.name}"
    with open(file_path, "wb") as f:
        f.write(uploaded_file.read())

    raw_text = clean_text(extract_text(file_path))
    chunks = chunk_text(raw_text, chunk_size=500)
    count = index_document(uploaded_file.name, chunks, collection)
    st.success(f"✅ Indexed {count} chunks from {uploaded_file.name}")

# --------- Chat History ---------
st.subheader("💬 Chat")
for user_msg, bot_msg in st.session_state.chat_history:
    st.markdown(f"**🧑 You:** {user_msg}")
    st.markdown(f"**🤖 Bot:** {bot_msg}")
    st.markdown("---")

# --------- Ask a Question ---------
user_question = st.text_input("✍️ Ask a question about the document:")
if st.button("Send") and user_question:
    in_context, retrieved = search_similar_chunks(user_question, collection)
    context_text = "\n\n".join([r["text"] for r in retrieved])
    # prompt = build_prompt(user_question, retrieved)

    answer_text = ""
    answer_box = st.empty()

    for token in run_llm_strict(llm, context_text, user_question):
        answer_text += token
        answer_box.markdown(f"**🤖 Bot:** {answer_text}")

    st.session_state.chat_history.append((user_question, answer_text))
    st.rerun()
