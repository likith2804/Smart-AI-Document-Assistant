from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

from dotenv import load_dotenv
import google.generativeai as genai
import os
import time

# Load env
load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# Load PDF
def load_pdf(file_path):
    loader = PyPDFLoader(file_path)
    return loader.load()

# Split text
def split_text(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    return splitter.split_documents(documents)

# Create vector store
def create_vector_store(chunks):
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )
    return FAISS.from_documents(chunks, embeddings)

# Safe Gemini call (retry if limit hit)
def safe_generate(model, prompt):
    try:
        return model.generate_content(prompt)
    except Exception:
        time.sleep(5)
        return model.generate_content(prompt)

# Ask question (OPTIMIZED)
def ask_question(vectorstore, query, mode="Normal"):
    docs = vectorstore.similarity_search(query, k=3)

    context = "\n".join([doc.page_content for doc in docs])

    # Smart command
    if "summary" in query.lower():
        query = "Give a detailed summary of the document"

    # Mode handling
    if mode == "Beginner":
        style = "Explain in very simple terms."
    elif mode == "Expert":
        style = "Give a detailed technical explanation."
    else:
        style = "Give a clear answer."

    model = genai.GenerativeModel("gemini-2.5-flash")

    # 🔥 SINGLE PROMPT (Answer + Suggestions)
    prompt = f"""
    You are an AI assistant.

    Rules:
    - Answer ONLY from the context
    - If not found, say "Not available in document"
    - {style}

    Context:
    {context}

    Question:
    {query}

    Format:
    Answer:
    <your answer>

    Suggestions:
    1.
    2.
    3.
    """

    response = safe_generate(model, prompt)
    text = response.text.strip()

    # Split answer and suggestions
    if "Suggestions:" in text:
        answer, suggestions = text.split("Suggestions:")
    else:
        answer = text
        suggestions = ""

    return answer.strip(), docs, suggestions.strip()
