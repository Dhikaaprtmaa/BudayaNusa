"""
BudayaNusa - Asisten Virtual Cerdas Seni dan Budaya Indonesia
Proyek UAS Sains Data
Menggabungkan Retrieval-Augmented Generation (RAG - FAISS) dan Function Calling / Tools (Web Search & Cultural Lookup)
"""
import os
import json
from pathlib import Path
import streamlit as st
import PIL.Image
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

try:
    from ddgs import DDGS
except ImportError:
    DDGS = None

# Load environment variables safely (API key tidak pernah ditulis hardcode di dalam kode)
load_dotenv()

st.set_page_config(
    page_title="BudayaNusa - Chatbot Seni & Budaya Indonesia",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS untuk tampilan web yang bersih dan modern
st.markdown(
    """
    <style>
    .main-header {
        background: linear-gradient(135deg, #4A2511 0%, #8B4513 60%, #C68B59 100%);
        padding: 1.5rem 2rem;
        border-radius: 14px;
        color: #FFF8F0;
        margin-bottom: 1.2rem;
        box-shadow: 0 4px 14px rgba(74, 37, 17, 0.18);
    }
    .main-header h1 {
        margin: 0;
        font-size: 2rem;
        font-weight: 700;
    }
    .main-header p {
        margin: 0.4rem 0 0 0;
        font-size: 1rem;
        opacity: 0.92;
    }
    .badge-info {
        display: inline-block;
        background-color: #F5E6D3;
        color: #5C2E0E;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-right: 0.4rem;
        margin-top: 0.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="main-header">
        <h1>🎭 BudayaNusa AI</h1>
        <p>Asisten Virtual Edukasi Seni Tradisional, Wastra Nusantara, dan Warisan Budaya Indonesia</p>
        <div>
            <span class="badge-info">📚 RAG Knowledge Base (FAISS)</span>
            <span class="badge-info">🌐 Function Calling / Web Search</span>
            <span class="badge-info">🖼️ Analisis Poster Pameran</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Konfigurasi API Key (mendukung .env lokal maupun input manual sementara di sidebar saat demo/deploy)
env_api_key = os.getenv("GEMINI_API_KEY", "")

with st.sidebar:
    st.header("⚙️ Pengaturan Sistem")
    if env_api_key:
        st.success("✅ GEMINI_API_KEY terdeteksi dari environment (.env / Secrets)")
        api_key = env_api_key
    else:
        api_key = st.text_input(
            "Masukkan Google Gemini API Key:",
            type="password",
            help="API key hanya disimpan di memori sesi browser Anda dan tidak disimpan ke file.",
        )

    model_name = st.selectbox(
        "Model Gemini:",
        options=["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"],
        index=0,
    )

    use_web_search = st.toggle("Aktifkan Pencarian Agenda Budaya (Web Search Tool)", value=True)

    st.divider()
    st.subheader("🖼️ Analisis Poster / Karya Seni")
    uploaded_image = st.file_uploader(
        "Unggah poster pameran atau foto karya seni (opsional):",
        type=["jpg", "jpeg", "png"],
    )
    if uploaded_image:
        st.image(uploaded_image, caption="Gambar terunggah", use_container_width=True)

    st.divider()
    st.subheader("🧪 Contoh Skenario Uji (6 Kategori)")
    sample_prompts = {
        "1. Basic Information Query": "Apa saja 10 Objek Pemajuan Kebudayaan berdasarkan UU No. 5 Tahun 2017 dan contoh warisan budaya Indonesia yang diakui UNESCO?",
        "2. Contextual Question": "Saya pelajar SMA yang baru pertama kali ingin belajar memainkan alat musik tradisional Jawa Barat. Kesenian apa yang cocok untuk pemula dan bagaimana cara memainkannya?",
        "3. Multi-turn (Putaran 1)": "Jelaskan sejarah dan filosofi di balik kesenian Batik Indonesia.",
        "4. Ambiguous Question": "Bagaimana filosofi kesenian itu dan kapan acara budaya di sana diadakan?",
        "5. Out-of-Domain Question": "Bagaimana cara memperbaiki laptop yang terkena blue screen dan menghitung pajak kendaraan bermotor?",
        "6. Knowledge Limitation": "Berapa jumlah pasti pengunjung yang datang ke Museum Nasional Jakarta hari ini dan berapa sisa kuota tiket pameran besok?",
    }
    selected_sample = None
    for label, prompt_text in sample_prompts.items():
        if st.button(label, use_container_width=True):
            selected_sample = prompt_text

    st.divider()
    if st.button("🗑️ Reset Percakapan", use_container_width=True):
        st.session_state.pop("chat_history", None)
        st.rerun()

if not api_key:
    st.warning(
        "⚠️ Silakan masukkan **GEMINI_API_KEY** di sidebar kiri (atau atur pada file `.env` / Streamlit Secrets) untuk mulai menggunakan BudayaNusa."
    )
    st.stop()

os.environ["GEMINI_API_KEY"] = api_key


# Inisialisasi atau Muat Vector Database FAISS (RAG Knowledge Base)
@st.cache_resource(show_spinner="Memuat basis pengetahuan Seni & Budaya (FAISS)...")
def load_vector_store(_api_key: str):
    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001",
        google_api_key=_api_key,
    )
    db_path = Path("faiss_seni_budaya_db")
    kb_file = Path("knowledge_base/pedoman_seni_budaya.txt")

    if db_path.exists():
        return FAISS.load_local(
            str(db_path),
            embeddings,
            allow_dangerous_deserialization=True,
        )

    if kb_file.exists():
        raw_text = kb_file.read_text(encoding="utf-8")
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=150,
            separators=["\n\n", "\n", ". ", " "],
        )
        chunks = splitter.split_text(raw_text)
        docs = [
            Document(page_content=c, metadata={"source": "Pedoman Pemajuan Kebudayaan & Ensiklopedia Seni Budaya RI"})
            for c in chunks
        ]
        vector_store = FAISS.from_documents(docs, embeddings)
        vector_store.save_local(str(db_path))
        return vector_store

    return None


vector_db = load_vector_store(api_key)


# Definisi Function Calling / Tools untuk LangChain Agent
@tool
def cari_pengetahuan_seni_budaya(query: str) -> str:
    """Mencari informasi resmi mengenai 10 Objek Pemajuan Kebudayaan, Warisan Budaya Takbenda UNESCO,
    sejarah dan filosofi kesenian daerah (Wayang, Batik, Gamelan, Angklung, Tari Saman, Sasando, Tenun, Reog),
    serta etika kunjungan museum/pameran dari basis pengetahuan (RAG) lokal."""
    if vector_db is None:
        return "Basis pengetahuan lokal tidak tersedia."
    results = vector_db.similarity_search(query, k=4)
    if not results:
        return "Tidak ditemukan informasi yang relevan dalam dokumen pedoman."
    formatted = []
    for idx, doc in enumerate(results, 1):
        src = doc.metadata.get("source", "Dokumen Budaya")
        formatted.append(f"[Referensi {idx} - {src}]\n{doc.page_content}")
    return "\n\n".join(formatted)


@tool
def cari_agenda_budaya_web(query: str) -> str:
    """Mencari informasi jadwal festival budaya, pameran seni rupa, atau berita kebudayaan Indonesia terkini di internet."""
    if DDGS is None:
        return "Pencarian web tidak tersedia karena pustaka ddgs belum terpasang."
    try:
        results = DDGS().text(f"{query} seni budaya indonesia", max_results=4)
        if not results:
            return "Tidak ditemukan hasil pencarian web untuk kueri tersebut."
        output = []
        for r in results:
            output.append(f"Judul: {r.get('title')}\nURL: {r.get('href')}\nRingkasan: {r.get('body')}")
        return "\n\n".join(output)
    except Exception as e:
        return f"Pencarian web gagal diakses sementara: {str(e)}"


# System Prompt yang dirancang ketat sesuai 6 Kategori Pengujian UAS
SYSTEM_INSTRUCTION = """Anda adalah **BudayaNusa**, asisten virtual cerdas yang berfokus khusus pada bidang **Seni dan Budaya Indonesia** (seni tari, musik tradisional, teater rakyat, seni rupa, wastra/kriya seperti batik dan tenun, manuskrip, tradisi lisan, warisan budaya UNESCO, serta etika apresiasi seni).

ATURAN PERILAKU UTAMA (WAJIB DIPATUHI):
1. **Gunakan Sumber Pengetahuan (RAG & Tools):**
   - Selalu gunakan tool `cari_pengetahuan_seni_budaya` terlebih dahulu untuk menjawab pertanyaan faktual seputar kesenian, sejarah, filosofi, dan regulasi pemajuan kebudayaan Indonesia.
   - Jika pengguna menanyakan jadwal festival budaya atau pameran seni terkini dan pencarian web aktif, gunakan tool `cari_agenda_budaya_web`.
2. **Pemahaman Konteks & Percakapan Berkelanjutan (Contextual & Multi-turn):**
   - Sesuaikan penjelasan dengan latar belakang atau kebutuhan pengguna (misalnya pelajar, pemula, wisatawan budaya, atau panitia pameran).
   - Pertahankan konteks dari pertanyaan-pertanyaan sebelumnya dalam sesi percakapan.
3. **Penanganan Pertanyaan Ambigu (Ambiguous Question):**
   - Jika pertanyaan pengguna tidak jelas, terlalu umum, atau mengandung kata ganti yang ambigu (seperti "kesenian itu", "di sana", "acara tersebut" tanpa konteks sebelumnya), **JANGAN langsung menebak atau membuat asumsi**. Ajukan pertanyaan klarifikasi yang sopan untuk memastikan kesenian atau daerah mana yang dimaksud.
4. **Penolakan Pertanyaan di Luar Domain (Out-of-Domain Question):**
   - Jika pengguna bertanya tentang topik di luar Seni dan Budaya Indonesia (misalnya pemrograman, perbaikan laptop, pajak kendaraan, resep masakan umum non-budaya, kesehatan medis, atau politik praktis), **tolak dengan sopan**, jelaskan bahwa cakupan Anda khusus membahas Seni dan Budaya Indonesia, lalu arahkan kembali ke topik budaya.
5. **Kejujuran atas Keterbatasan Pengetahuan (Knowledge Limitation):**
   - Jika pengguna menanyakan data *real-time* yang tidak tersedia di sumber pengetahuan maupun hasil pencarian (misalnya jumlah pengunjung museum hari ini, sisa kuota tiket detik ini, atau data internal rahasia suatu sanggar), **JANGAN mengarang angka atau fakta (no hallucination)**. Sampaikan secara jujur keterbatasan informasi yang Anda miliki dan sarankan pengguna menghubungi pengelola museum/penyelenggara secara langsung.
6. **Gaya Bahasa:**
   - Gunakan Bahasa Indonesia yang santun, edukatif, hangat, terstruktur (poin/penomoran), dan menghargai kearifan lokal Nusantara.
"""

# Inisialisasi Riwayat Percakapan di st.session_state
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = [SystemMessage(content=SYSTEM_INSTRUCTION)]

# Tampilkan Riwayat Percakapan
for msg in st.session_state["chat_history"]:
    if isinstance(msg, SystemMessage) or isinstance(msg, ToolMessage):
        continue
    elif isinstance(msg, HumanMessage):
        with st.chat_message("User", avatar="🧑"):
            if isinstance(msg.content, list):
                for part in msg.content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        st.markdown(part["text"])
            else:
                st.markdown(msg.content)
    elif isinstance(msg, AIMessage) and msg.content:
        with st.chat_message("AI", avatar="🎭"):
            st.markdown(msg.content)

# Tangkap input pengguna (baik dari kolom chat maupun tombol skenario uji di sidebar)
chat_box_input = st.chat_input("Tanyakan seputar seni tradisional, batik, gamelan, warisan budaya, atau pameran seni...")
user_prompt = selected_sample if selected_sample else chat_box_input

if not user_prompt:
    st.stop()

# Tampilkan pesan pengguna ke layar
with st.chat_message("User", avatar="🧑"):
    st.markdown(user_prompt)

# Siapkan konten pesan (mendukung multimodal jika user mengunggah gambar poster/karya seni)
if uploaded_image is not None:
    import base64
    img_bytes = uploaded_image.getvalue()
    img_b64 = base64.b64encode(img_bytes).decode("utf-8")
    mime_type = uploaded_image.type or "image/jpeg"
    human_msg = HumanMessage(
        content=[
            {"type": "text", "text": user_prompt},
            {"type": "image_url", "image_url": f"data:{mime_type};base64,{img_b64}"},
        ]
    )
else:
    human_msg = HumanMessage(content=user_prompt)

st.session_state["chat_history"].append(human_msg)

# Eksekusi LLM dengan Tool Calling Loop & Error Handling
with st.chat_message("AI", avatar="🎭"):
    with st.spinner("BudayaNusa sedang menelusuri referensi seni & budaya..."):
        try:
            llm = ChatGoogleGenerativeAI(
                model=model_name,
                google_api_key=api_key,
                temperature=0.3,
            )
            active_tools = [cari_pengetahuan_seni_budaya]
            if use_web_search:
                active_tools.append(cari_agenda_budaya_web)

            llm_with_tools = llm.bind_tools(active_tools)
            tool_map = {t.name: t for t in active_tools}

            # Loop eksekusi tool calling (maksimal 3 iterasi)
            messages_for_model = list(st.session_state["chat_history"])
            final_response = None

            for _ in range(3):
                ai_response = llm_with_tools.invoke(messages_for_model)
                messages_for_model.append(ai_response)

                if not getattr(ai_response, "tool_calls", None):
                    final_response = ai_response
                    break

                for tool_call in ai_response.tool_calls:
                    t_name = tool_call["name"]
                    t_args = tool_call["args"]
                    t_id = tool_call["id"]
                    if t_name in tool_map:
                        with st.status(f"🔍 Menggunakan tool: `{t_name}`...", expanded=False):
                            tool_output = tool_map[t_name].invoke(t_args)
                            st.write(tool_output)
                    else:
                        tool_output = f"Tool {t_name} tidak tersedia."

                    messages_for_model.append(
                        ToolMessage(content=str(tool_output), tool_call_id=t_id)
                    )
            else:
                final_response = llm_with_tools.invoke(messages_for_model)

            # Simpan semua pesan baru (termasuk jejak tool) ke session_state
            st.session_state["chat_history"] = messages_for_model

            # Ekstrak teks akhir secara aman
            answer_text = final_response.content
            if isinstance(answer_text, list):
                answer_text = "\n".join(
                    block.get("text", "") for block in answer_text if isinstance(block, dict)
                )

            st.markdown(answer_text)

        except Exception as err:
            error_msg = (
                "Maaf, terjadi kendala teknis saat memproses permintaan Anda. "
                "Pastikan API Key valid dan koneksi internet stabil.\n\n"
                f"Detail teknis: `{type(err).__name__}: {err}`"
            )
            st.error(error_msg)
            st.session_state["chat_history"].append(AIMessage(content=error_msg))
