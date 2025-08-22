import streamlit as st
import PyPDF2
from google import genai

API_KEY = "AIzaSyA2E-QdksLrOIKi4zKUyLp8N07anL7hLvg" 
client = genai.Client(api_key=API_KEY)

MAX_CHARS_PER_CHUNK = 2000  # batas panjang teks per request

# -------------------------
# ANTARMUKA STREAMLIT
# -------------------------
st.title("📄SMILE Chatbot")

# Session state untuk menyimpan konteks
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "pdf_text" not in st.session_state:
    st.session_state.pdf_text = ""

uploaded_file = st.file_uploader("Upload file PDF", type="pdf")

if uploaded_file:
    # Baca teks dari PDF
    pdf_reader = PyPDF2.PdfReader(uploaded_file)
    pdf_text = ""
    for page in pdf_reader.pages:
        text = page.extract_text()
        if text:
            pdf_text += text + "\n"
    st.session_state.pdf_text = pdf_text
    st.write("PDF berhasil dibaca. Silakan ajukan pertanyaan.")

user_question = st.text_input("Tulis pertanyaanmu:")

if st.button("Kirim") and user_question:
    pdf_text = st.session_state.pdf_text
    # Potong PDF menjadi beberapa chunk
    chunks = [pdf_text[i:i+MAX_CHARS_PER_CHUNK] for i in range(0, len(pdf_text), MAX_CHARS_PER_CHUNK)]
    context_text = "\n\n".join(chunks)

    # Gabungkan chat history
    prompt_text = "Gunakan informasi berikut dari dokumen PDF untuk menjawab pertanyaan.\n\n"
    for past_q, past_a in st.session_state.chat_history:
        prompt_text += f"Pertanyaan: {past_q}\nJawaban: {past_a}\n\n"

    prompt_text += f"Dokumen:\n{context_text}\n\nPertanyaan terbaru: {user_question}\nJawaban:"

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt_text
        )

        answer = response.text
        st.success(answer)

        # Simpan pertanyaan dan jawaban ke chat history
        st.session_state.chat_history.append((user_question, answer))

    except Exception as e:
        st.error(f"Ada error: {e}")

# Tampilkan riwayat chat
if st.session_state.chat_history:
    st.write("### Riwayat Tanya Jawab:")
    for q, a in st.session_state.chat_history:
        st.markdown(f"**Q:** {q}")
        st.markdown(f"**A:** {a}\n")
