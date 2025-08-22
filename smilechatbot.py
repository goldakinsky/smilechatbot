import os
import streamlit as st
from dotenv import load_dotenv
import google.generativeai as genai
import chromadb
from chromadb.config import Settings
from pypdf import PdfReader
import pandas as pd
import uuid

# --- Load API key ---
load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# --- Setup Gemini model ---
model = genai.GenerativeModel("gemini-1.5-flash")

# --- Setup Chroma (persistent storage) ---
client = chromadb.PersistentClient(path="storage", settings=Settings(anonymized_telemetry=False))
collection = client.get_or_create_collection(name="knowledge_base")

# --- Helper functions ---
def extract_pdf(file) -> str:
    """Ekstrak teks dari PDF"""
    text = ""
    try:
        reader = PdfReader(file)
        for page in reader.pages:
            text += page.extract_text() or ""
    except Exception as e:
        st.error(f"Gagal baca PDF: {e}")
    return text

def extract_excel(file) -> str:
    """Ekstrak teks dari Excel (semua sheet)"""
    text = ""
    try:
        df = pd.read_excel(file, sheet_name=None)
        for sheet, data in df.items():
            text += f"\n--- Sheet: {sheet} ---\n"
            text += data.to_csv(index=False)
    except Exception as e:
        st.error(f"Gagal baca Excel: {e}")
    return text

def split_text(text: str, chunk_size: int = 1000, overlap: int = 100):
    """Bagi teks panjang jadi potongan"""
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

def add_to_chroma(file_name: str, text: str):
    """Simpan dokumen ke knowledge base permanen (Chroma)"""
    chunks = split_text(text)
    ids = []
    for idx, chunk in enumerate(chunks):
        emb = genai.embed_content(model="text-embedding-004", content=chunk)["embedding"]
        uid = f"{file_name}-{uuid.uuid4()}"
        collection.add(
            ids=[uid],
            documents=[chunk],
            metadatas=[{"source": file_name}]
        )
        ids.append(uid)
    return ids

# --- Streamlit UI ---
st.set_page_config(page_title="SMILE Chatbot", layout="wide")
st.title("🤖 SMILE Chatbot")

# Session states
if "uploaded_docs" not in st.session_state:
    st.session_state.uploaded_docs = {}  # {filename: {"text": "..."}}
if "kb_docs" not in st.session_state:
    st.session_state.kb_docs = {}  # {filename: {"ids": [..]}}

# Sidebar
st.sidebar.header("📂 Daftar Dokumen")
uploaded_files = st.sidebar.file_uploader("Upload Dokumen", type=["pdf", "xlsx"], accept_multiple_files=True)

# Handle uploads
if uploaded_files:
    for file in uploaded_files:
        if file.name not in st.session_state.uploaded_docs and file.name not in st.session_state.kb_docs:
            if file.name.lower().endswith(".pdf"):
                text = extract_pdf(file)
            elif file.name.lower().endswith(".xlsx"):
                text = extract_excel(file)
            else:
                text = ""

            if text.strip():
                st.session_state.uploaded_docs[file.name] = {"text": text}

# Tampilkan daftar dokumen aktif
if st.session_state.uploaded_docs:
    for fname in list(st.session_state.uploaded_docs.keys()):
        st.sidebar.write(f"📄 {fname}")
        col1, col2 = st.sidebar.columns(2)
        with col1:
            if st.button(f"Simpan ke Knowledge Base", key=f"save_{fname}"):
                text = st.session_state.uploaded_docs[fname]["text"]
                ids = add_to_chroma(fname, text)
                st.session_state.kb_docs[fname] = {"ids": ids}
                del st.session_state.uploaded_docs[fname]
                st.sidebar.success(f"{fname} disimpan ke KB ✅")
        with col2:
            if st.button("Hapus", key=f"del_{fname}"):
                del st.session_state.uploaded_docs[fname]
                st.sidebar.warning(f"{fname} dihapus ❌")

st.sidebar.header("📚 Knowledge Base")
if st.session_state.kb_docs:
    for fname, info in list(st.session_state.kb_docs.items()):
        st.sidebar.write(f"✅ {fname}")
        if st.button("Hapus dari KB", key=f"remove_{fname}"):
            try:
                collection.delete(ids=info["ids"])
            except Exception as e:
                st.error(f"Gagal hapus dari KB: {e}")
            del st.session_state.kb_docs[fname]
            st.sidebar.warning(f"{fname} dihapus dari KB ❌")

if st.sidebar.button("Hapus Semua Knowledge Base"):
    try:
        all_docs = collection.get()
        all_ids = all_docs['ids']
        if all_ids:
            collection.delete(ids=all_ids)
        st.session_state.kb_docs.clear()
        st.sidebar.warning("Semua knowledge base terhapus ❌")
    except Exception as e:
        st.error(f"Gagal hapus semua KB: {e}")

# --- Chat UI ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Tanya sesuatu..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Cari context dari KB permanen (Chroma)
    results = collection.query(query_texts=[prompt], n_results=3)
    kb_docs_text = []
    if results and "documents" in results and results["documents"]:
        for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
            kb_docs_text.append(f"(Sumber: {meta['source']}) {doc}")

    # Tambah context dari dokumen aktif (uploaded, belum disimpan)
    for fname, data in st.session_state.uploaded_docs.items():
        kb_docs_text.append(f"(Sumber: {fname}) {data['text']}")

    context_text = "\n\n".join(kb_docs_text)

    final_prompt = f"""
    Kamu adalah asisten yang menjawab berdasarkan dokumen berikut (jika relevan).
    Jika tidak ada jawaban yang sesuai dokumen, jawab dengan pengetahuan umum.

    {context_text}

    Pertanyaan: {prompt}
    """

    response = model.generate_content(final_prompt)
    answer = response.text.strip()

    st.session_state.messages.append({"role": "assistant", "content": answer})
    with st.chat_message("assistant"):
        st.markdown(answer)
