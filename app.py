import os
import streamlit as st
from dotenv import load_dotenv
import google.generativeai as genai
import chromadb
from chromadb.config import Settings
from pypdf import PdfReader
import pandas as pd

# Load API key
load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# Setup Gemini model
model = genai.GenerativeModel("gemini-1.5-flash")

# Setup Chroma (persistent)
client = chromadb.PersistentClient(path="storage", settings=Settings(anonymized_telemetry=False))
collection = client.get_collection(name="knowledge_base")

# --- Helper functions ---
def extract_pdf(file) -> str:
    text = ""
    try:
        reader = PdfReader(file)
        for page in reader.pages:
            text += page.extract_text() or ""
    except Exception as e:
        st.error(f"Gagal baca PDF: {e}")
    return text

def extract_excel(file) -> str:
    text = ""
    try:
        df = pd.read_excel(file, sheet_name=None)  # semua sheet
        for _, data in df.items():
            text += data.to_csv(index=False)
    except Exception as e:
        st.error(f"Gagal baca Excel: {e}")
    return text

def ingest_to_chroma(file_name: str, text: str, collection):
    """Potong teks, embed, lalu simpan ke Chroma"""
    chunks = [text[i:i+1000] for i in range(0, len(text), 1000)]
    for idx, chunk in enumerate(chunks):
        emb = genai.embed_content(
            model="text-embedding-004",
            content=chunk
        )["embedding"]
        collection.add(
            ids=[f"{file_name}-{idx}"],
            documents=[chunk],
            metadatas=[{"source": file_name}]
        )
    return len(chunks)

# --- Streamlit UI ---
st.set_page_config(page_title="Chatbot PDF + Excel", layout="wide")
st.title("🤖 Chatbot Dokumen (PDF + Excel)")

st.sidebar.header("Upload Dokumen Baru")
uploaded_files = st.sidebar.file_uploader("Upload file", type=["pdf", "xlsx"], accept_multiple_files=True)

if uploaded_files:
    for file in uploaded_files:
        if file.name.lower().endswith(".pdf"):
            text = extract_pdf(file)
        elif file.name.lower().endswith(".xlsx"):
            text = extract_excel(file)
        else:
            continue

        if text.strip():
            ingest_to_chroma(file.name, text, collection)
            # ✅ Notifikasi hijau hanya nama file
            st.sidebar.success(f"{file.name} berhasil di-ingest")

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Tanya sesuatu..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Query dari index (default + upload)
    results = collection.query(query_texts=[prompt], n_results=3)
    docs = results["documents"][0]
    metadatas = results["metadatas"][0]
    context_text = "\n\n".join([f"Sumber: {m['source']}\n{d}" for d, m in zip(docs, metadatas)])

    final_prompt = f"""
    Kamu adalah asisten yang menjawab hanya berdasarkan dokumen berikut:

    {context_text}

    Pertanyaan: {prompt}

    Jawab dengan jelas dan ringkas, sebutkan sumber jika relevan.
    """

    response = model.generate_content(final_prompt)
    answer = response.text.strip()

    st.session_state.messages.append({"role": "assistant", "content": answer})
    with st.chat_message("assistant"):
        st.markdown(answer)
