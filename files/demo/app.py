import streamlit as st
import os
import requests
import PyPDF2
import docx
import re
from dotenv import load_dotenv

load_dotenv()

# ========== CONFIG ==========
PERPLEXITY_API_URL = "https://api.perplexity.ai/chat/completions"
PERPLEXITY_API_KEY = os.getenv("PERPLEXITY_API_KEY")  # Put your token in .env

# ========== HELPER FUNCTIONS ==========
def read_pdf(file_path):
    text = ""
    with open(file_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text

def read_docx(file_path):
    doc = docx.Document(file_path)
    return "\n".join([para.text for para in doc.paragraphs if para.text.strip()])

def chunk_text(text, max_chars=2500):
    """Split text into manageable chunks."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + max_chars
        chunks.append(text[start:end])
        start = end
    return chunks

def clean_think_blocks(text):
    """Remove <think> sections."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

def extract_questions(text):
    """Extract only lines ending with '?'."""
    lines = text.split("\n")
    questions = [line.strip() for line in lines if line.strip().endswith("?")]
    return questions

def generate_questions_from_chunk(chunk, num_questions_per_chunk=20):
    """Call Perplexity API for a single chunk."""
    headers = {
        "Authorization": f"Bearer {PERPLEXITY_API_KEY}",
        "Content-Type": "application/json"
    }

    messages = [
        {"role": "system", "content": "You are a question generator. ONLY output questions. Do NOT include explanations, reasoning, or summaries."},
        {"role": "user", "content": f"Generate {num_questions_per_chunk} questions from the following text. Output only questions, one per line:\n\n{chunk}"}
    ]

    payload = {
        "model": "sonar-deep-research",
        "messages": messages
    }

    response = requests.post(PERPLEXITY_API_URL, json=payload, headers=headers)
    if response.status_code == 200:
        data = response.json()
        content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
        cleaned = clean_think_blocks(content)
        questions = extract_questions(cleaned)
        return questions
    else:
        st.error(f"API Error: {response.status_code} {response.text}")
        return []

def generate_questions_full(text, target_count=150):
    """Generate questions for full document using chunks."""
    chunks = chunk_text(text)
    all_questions = []

    # Distribute target_count approximately equally among chunks
    per_chunk = max(1, target_count // len(chunks))

    for chunk in chunks:
        chunk_questions = generate_questions_from_chunk(chunk, per_chunk)
        all_questions.extend(chunk_questions)

    # Remove duplicates and trim/pad to target_count
    unique_questions = list(dict.fromkeys(all_questions))  # preserve order
    if len(unique_questions) > target_count:
        unique_questions = unique_questions[:target_count]
    elif len(unique_questions) < target_count:
        st.warning(f"Only {len(unique_questions)} unique questions generated; fewer than {target_count}.")

    return unique_questions

# ========== STREAMLIT UI ==========
st.title("Generate 150 Questions from Document")

uploaded_file = st.file_uploader("Upload PDF or DOCX", type=["pdf", "docx"])

if uploaded_file:
    st.info("Processing document...")
    temp_file_path = "temp_file"
    with open(temp_file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    if uploaded_file.type == "application/pdf":
        doc_text = read_pdf(temp_file_path)
    elif uploaded_file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        doc_text = read_docx(temp_file_path)
    else:
        st.error("Unsupported file type")
        doc_text = ""

    if doc_text:
        st.success("Document read successfully!")
        if st.button("Generate 150 Questions"):
            with st.spinner("Generating questions..."):
                questions = generate_questions_full(doc_text, 150)
                if questions:
                    st.write("### Generated Questions")
                    for i, q in enumerate(questions, start=1):
                        st.write(f"{i}. {q}")
                else:
                    st.warning("No questions generated. Try shorter text or splitting document into smaller parts.")
