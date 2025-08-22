import os
from pathlib import Path
from dotenv import load_dotenv
import google.generativeai as genai
from pypdf import PdfReader
import pandas as pd
import chromadb
from chromadb.config import Settings
from tqdm import tqdm

# Load API key
load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# Konfigurasi ChromaDB (persistent)
client = chromadb.PersistentClient(path="storage", settings=Settings(anonymized_telemetry=False))
collection = client.get_or_create_collection(name="knowledge_base")

# Folder data
data_dir = Path("data")

def extract_pdf(file_path: Path) -> str:
    """Ekstrak teks dari PDF"""
    text = ""
    try:
        reader = PdfReader(str(file_path))
        for page in reader.pages:
            text += page.extract_text() or ""
    except Exception as e:
        print(f"[WARNING] Gagal baca PDF {file_path.name}: {e}")
    return text

def extract_excel(file_path: Path) -> str:
    """Ekstrak teks dari Excel (gabungkan semua sheet)"""
    text = ""
    try:
        xls = pd.ExcelFile(file_path)
        for sheet in xls.sheet_names:
            df = xls.parse(sheet)
            text += df.to_csv(index=False)  # ubah jadi CSV string
    except Exception as e:
        print(f"[WARNING] Gagal baca Excel {file_path.name}: {e}")
    return text

def embed_text(text: str):
    """Buat embedding dari teks pakai Gemini"""
    emb = genai.embed_content(
        model="text-embedding-004",
        content=text
    )
    return emb["embedding"]

def ingest_files():
    files = list(data_dir.glob("*"))
    if not files:
        print("⚠️ Tidak ada file di folder data/")
        return
    
    for file in tqdm(files, desc="Ingesting files"):
        if file.suffix.lower() == ".pdf":
            content = extract_pdf(file)
        elif file.suffix.lower() in [".xls", ".xlsx"]:
            content = extract_excel(file)
        else:
            print(f"[SKIP] Format tidak didukung: {file.name}")
            continue

        if not content.strip():
            print(f"[SKIP] {file.name} kosong atau tidak bisa diekstrak")
            continue

        # Bagi konten jadi potongan kecil (biar efisien embedding)
        chunks = [content[i:i+1500] for i in range(0, len(content), 1500)]
        print(f"→ {file.name}: {len(chunks)} chunks")

        # Masukkan ke Chroma
        for idx, chunk in enumerate(chunks):
            emb = embed_text(chunk)
            collection.add(
                ids=[f"{file.stem}-{idx}"],
                documents=[chunk],
                metadatas=[{"source": file.name}]
            )

    print("✅ Ingest selesai! Index tersimpan di storage/")

if __name__ == "__main__":
    ingest_files()
