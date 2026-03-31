import streamlit as st
import base64
import time
from gtts import gTTS
import tempfile

from rag_pipeline import load_pdf, split_text, create_vector_store, ask_question

st.set_page_config(page_title="AI Document Assistant", layout="wide")

# CSS Styling
st.markdown("""
<style>
.chat-user {
    background: #2563eb;
    color: white;
    padding: 10px;
    border-radius: 10px;
    margin: 5px;
}
.chat-bot {
    background: #1e293b;
    color: white;
    padding: 10px;
    border-radius: 10px;
    margin: 5px;
}
</style>
""", unsafe_allow_html=True)

st.markdown("<h1 style='text-align:center;'>🧠 Smart AI Document Assistant</h1>", unsafe_allow_html=True)

uploaded_file = st.file_uploader("📄 Upload PDF", type="pdf")

mode = st.selectbox("🧠 Mode", ["Normal", "Beginner", "Expert"])

if "history" not in st.session_state:
    st.session_state.history = []

if uploaded_file:
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    docs = load_pdf("temp.pdf")
    chunks = split_text(docs)
    vectorstore = create_vector_store(chunks)

    st.success("✅ PDF processed!")

    # PDF Preview
    with open("temp.pdf", "rb") as f:
        base64_pdf = base64.b64encode(f.read()).decode('utf-8')

    st.markdown(f"""
    <iframe src="data:application/pdf;base64,{base64_pdf}" width="100%" height="400"></iframe>
    """, unsafe_allow_html=True)

    # Smart Buttons
    col1, col2, col3 = st.columns(3)
    if col1.button("📄 Summarize"):
        st.session_state.query = "Give a summary of the document"
    if col2.button("🎯 Key Points"):
        st.session_state.query = "Give key points"
    if col3.button("❓ Questions"):
        st.session_state.query = "Generate questions from document"

    query = st.text_input("💬 Ask something:", value=st.session_state.get("query", ""))

    if query:
        with st.spinner("Thinking... 🤖"):
            answer, source_docs, suggestions = ask_question(vectorstore, query, mode)

        st.session_state.history.append((query, answer, source_docs))

        # Typing Animation
        placeholder = st.empty()
        full_text = ""
        for char in answer:
            full_text += char
            placeholder.markdown(f"<div class='chat-bot'>🤖 {full_text}</div>", unsafe_allow_html=True)
            time.sleep(0.01)

        # 🔊 TEXT TO SPEECH
        st.markdown("### 🔊 Listen to Answer")
        if st.button("▶ Play Voice"):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as fp:
                tts = gTTS(answer)
                tts.save(fp.name)
                st.audio(fp.name)

        # Sources
        st.markdown("### 📄 Sources")
        for doc in source_docs:
            st.markdown(f"""
            📌 Page {doc.metadata.get('page', 'N/A')}  
            > {doc.page_content[:150]}...
            """)

        # Suggestions
        st.markdown("### 💡 Suggested Questions")
        for q in suggestions.split("\n"):
            if q.strip():
                st.markdown(f"👉 {q}")

# Chat History
for q, a, s in st.session_state.history:
    st.markdown(f"<div class='chat-user'>👤 {q}</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='chat-bot'>🤖 {a}</div>", unsafe_allow_html=True)

if st.button("🗑 Clear Chat"):
    st.session_state.history = []
    