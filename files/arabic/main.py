import streamlit as st
from document_loader import extract_text, clean_text
from text_utils import chunk_text
from vector_store import get_chroma_collection, index_document, search_similar_chunks
from files.arabic.llm_utils import load_llama_model, run_llm_stream
from prompts import build_prompt
from translator import ArabicEnglishTranslator
import os
import tempfile

st.set_page_config(page_title="🤖 Arabic Chatbot", layout="wide")
st.title("📄 Chatbot عربي سريع للوثائق")

# --------- Initialize Session State ---------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # store (user, assistant) messages

if "file_processed" not in st.session_state:
    st.session_state.file_processed = False

# Load the LLaMA model once
if "llm_model" not in st.session_state:
    try:
        with st.spinner("🔄 جاري تحميل نموذج الذكاء الاصطناعي..."):
            st.session_state.llm_model = load_llama_model()
    except Exception as e:
        st.error(f"❌ فشل في تحميل نموذج الذكاء الاصطناعي: {e}")
        st.session_state.llm_model = None

# Load/create the collection once
if "collection" not in st.session_state:
    st.session_state.collection = get_chroma_collection()

# Initialize translator once
if "translator" not in st.session_state:
    with st.spinner("🔄 جاري تحميل نظام الترجمة..."):
        st.session_state.translator = ArabicEnglishTranslator()

collection = st.session_state.collection
translator = st.session_state.translator

# --------- File Upload ---------
st.sidebar.header("📤 رفع الملفات")
uploaded_file = st.sidebar.file_uploader("اختر ملف (PDF/DOCX/TXT)", type=["pdf", "docx", "txt"])

if uploaded_file and not st.session_state.file_processed:
    # Create temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
        tmp_file.write(uploaded_file.read())
        tmp_path = tmp_file.name

    try:
        with st.spinner("🔄 جاري معالجة الملف وفهرسته..."):
            raw_text = extract_text(tmp_path)
            if not raw_text.strip():
                st.sidebar.error("❌ لا يمكن استخراج نص من الملف")
            else:
                cleaned_text = clean_text(raw_text)
                chunks = chunk_text(cleaned_text)
                if chunks:
                    count = index_document(uploaded_file.name, chunks, collection)
                    st.sidebar.success(f"✅ تمت فهرسة {count} مقاطع من الملف")
                    st.session_state.file_processed = True
                else:
                    st.sidebar.error("❌ لا توجد مقاطع نصية كافية في الملف")
    except Exception as e:
        st.sidebar.error(f"❌ خطأ في معالجة الملف: {e}")
    finally:
        # Clean up temp file
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

# --------- Chat Display ---------
st.subheader("الدردشة")
chat_container = st.container()
with chat_container:
    for user_msg, bot_msg in st.session_state.chat_history:
        st.markdown(f"**🧑 أنت:** {user_msg}")
        st.markdown(f"**🤖 البوت:** {bot_msg}")
        st.markdown("---")

# --------- Input at Bottom ---------
input_container = st.container()
with input_container:
    user_question = st.text_input("✍️ اكتب سؤالك عن المستند:", key="input")

    col1, col2 = st.columns([1, 6])
    with col1:
        send_button = st.button("إرسال", type="primary")
    
    if (send_button or user_question) and user_question.strip():
        if st.session_state.llm_model is None:
            st.error("❌ نموذج الذكاء الاصطناعي غير متوفر. يرجى التحقق من التثبيت.")
        else:
            # Translate Arabic query to English for context retrieval
            with st.spinner("🔄 جاري ترجمة السؤال..."):
                english_query = translator.arabic_to_english(user_question)
            
            # Search relevant chunks using English query
            with st.spinner("🔄 جاري البحث في المستند..."):
                in_context, retrieved = search_similar_chunks(english_query, collection)
                prompt = build_prompt(english_query, retrieved, in_context)

            # Generate answer using the already loaded model
            llm = st.session_state.llm_model
            english_answer = ""
            answer_box = st.empty()

            with st.spinner("🔄 جاري توليد الإجابة..."):
                try:
                    for token in run_llm_stream(llm, prompt):
                        english_answer += token
                        # Translate English answer to Arabic for display
                        if english_answer.strip():
                            arabic_answer = translator.english_to_arabic(english_answer)
                            answer_box.markdown(f"**🤖 البوت:** {arabic_answer}")

                    # Final translation to ensure complete answer is in Arabic
                    final_arabic_answer = translator.english_to_arabic(english_answer)
                    
                    # Save to history
                    st.session_state.chat_history.append((user_question, final_arabic_answer))
                    st.rerun()
                except Exception as e:
                    st.error(f"❌ خطأ في توليد الإجابة: {e}")

# --------- Sidebar Info ---------
st.sidebar.markdown("---")
st.sidebar.header("ℹ️ معلومات")
st.sidebar.info(
    "هذا البوت يمكنه:\n"
    "• قراءة ملفات PDF, DOCX, TXT\n"
    "• البحث في المحتوى باللغة الإنجليزية\n"
    "• الإجابة باللغة العربية\n"
    "• العمل بدون اتصال بالإنترنت"
)

# Clear chat button
if st.sidebar.button("🗑️ مسح المحادثة"):
    st.session_state.chat_history = []
    st.session_state.file_processed = False
    st.rerun()

# Upload new file button
if st.sidebar.button("📄 رفع ملف جديد"):
    st.session_state.file_processed = False
    st.rerun()