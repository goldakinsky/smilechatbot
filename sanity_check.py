import os
from dotenv import load_dotenv
import google.generativeai as genai
from pypdf import PdfReader
import pandas as pd
import chromadb
from chromadb.config import Settings
from pathlib import Path

load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")
assert api_key, "GOOGLE_API_KEY belum diset di .env"
genai.configure(api_key=api_key)

# 1) Cek chat Gemini
model = genai.GenerativeModel("gemini-1.5-flash")
chat_resp = model.generate_content("Halo, balas dengan satu kata: OK")
print("Gemini Chat OK:", chat_resp.text.strip())

# 2) Cek embeddings
emb = genai.embed_content(
    model="text-embedding-004",
    content="Ini contoh kalimat untuk diuji embedding."
)
vec = emb["embedding"]
print("Embeddings OK. Dimensi:", len(vec))

# 3) Cek Excel (buat sample jika belum ada)
data_dir = Path("data")
data_dir.mkdir(exist_ok=True)
xlsx_path = data_dir / "sample.xlsx"
if not xlsx_path.exists():
    df = pd.DataFrame({
        "id": [1, 2, 3],
        "pertanyaan": ["Apa itu RAG?", "Siapa pengguna?", "Kapan release?"],
        "jawaban": ["Retrieval-Augmented Generation", "Internal", "Q4"]
    })
    df.to_excel(xlsx_path, index=False)
df_loaded = pd.read_excel(xlsx_path)
print("Excel OK. Baris:", len(df_loaded))

# 4) Cek PDF (opsional): letakkan file apa saja di data/sample.pdf untuk tes
for pdf_file in data_dir.glob("*.pdf"):
    text = ""
    with open(pdf_file, "rb") as f:
        reader = PdfReader(f)
        for page in reader.pages:
            text += page.extract_text() or ""
    print(f"PDF OK: {pdf_file.name}, panjang teks: {len(text)}")

# 5) Cek Chroma (persist)
client = chromadb.PersistentClient(path="storage", settings=Settings(anonymized_telemetry=False))
coll = client.get_or_create_collection(name="test_index")
coll.add(
    ids=["doc-1"],
    documents=["Contoh dokumen untuk uji simpan di Chroma."],
    metadatas=[{"source": "sanity_check"}]
)
res = coll.query(query_texts=["dokumen uji"], n_results=1)
print("Chroma OK. Hasil query:", res.get("ids"))
print("=== Semua sanity check selesai ===")
