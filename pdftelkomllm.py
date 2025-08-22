import streamlit as st
from openai import OpenAI
import PyPDF2
from docx import Document

# --------- Setup Telkom LLM Client ----------
client = OpenAI(
    api_key="randomkey",
    base_url="https://telkom-ai-dag-api.apilogy.id/Telkom-LLM/0.0.4/llm",
    default_headers={"x-api-key": "v3BkwR9mkpmAtQZqLGjyXoc3oGcyxBRq"}
)

# --------- Streamlit App ----------
st.title("📄SMILE Chatbot")

# Upload dokumen
uploaded_file = st.file_uploader("Upload dokumen (PDF/TXT/DOCX)", type=["pdf", "txt", "docx"])

document_text = ""
if uploaded_file:
    if uploaded_file.type == "application/pdf":
        pdf_reader = PyPDF2.PdfReader(uploaded_file)
        document_text = "\n".join([page.extract_text() for page in pdf_reader.pages])
    elif uploaded_file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        doc = Document(uploaded_file)
        document_text = "\n".join([para.text for para in doc.paragraphs])
    elif uploaded_file.type == "text/plain":
        document_text = uploaded_file.read().decode("utf-8")
    else:
        st.warning("Format dokumen tidak didukung!")

# Simpan riwayat chat di session_state
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "system", "content": "You are a helpful assistant."}]

# Simpan dokumen di session_state agar tidak ditambahkan berulang
if "document_added" not in st.session_state:
    st.session_state.document_added = False

# Fungsi perkiraan token kasar
def count_tokens(messages):
    return sum(len(m["content"].split()) for m in messages)

MAX_TOKENS = 30000  # sesuaikan dengan limit model

user_input = st.text_input("Tanya sesuatu:")

if st.button("Kirim") and user_input:
    # Tambahkan dokumen sekali saja
    if document_text and not st.session_state.document_added:
        st.session_state.messages.append({"role": "system", "content": f"Berikut isi dokumen:\n{document_text}"})
        st.session_state.document_added = True

    # Tambahkan pertanyaan user
    st.session_state.messages.append({"role": "user", "content": user_input})

    # Potong pesan lama jika melebihi MAX_TOKENS
    while count_tokens(st.session_state.messages) > MAX_TOKENS:
        # jangan hapus system message pertama
        if len(st.session_state.messages) > 1:
            st.session_state.messages.pop(1)
        else:
            break

    # Kirim ke Telkom LLM
    resp = client.chat.completions.create(
        model="telkom-ai",
        messages=st.session_state.messages
    )

    bot_reply = resp.choices[0].message.content
    st.session_state.messages.append({"role": "assistant", "content": bot_reply})

# Tampilkan chat
for msg in st.session_state.messages[1:]:
    if msg["role"] == "user":
        st.markdown(f"**You:** {msg['content']}")
    elif msg["role"] == "assistant":
        st.markdown(f"**Bot:** {msg['content']}")

