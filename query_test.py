import chromadb
from chromadb.config import Settings

# Koneksi ke storage existing
client = chromadb.PersistentClient(path="storage", settings=Settings(anonymized_telemetry=False))
collection = client.get_collection(name="knowledge_base")

# Tes query
res = collection.query(query_texts=["Apa isi file ini?"], n_results=2)
print("Hasil query:", res["documents"])
print("Sumber:", res["metadatas"])
