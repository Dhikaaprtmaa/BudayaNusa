# 🎭 BudayaNusa AI — Chatbot Seni dan Budaya Indonesia

Proyek Ujian Akhir Semester (UAS) Mata Kuliah **Sains Data**.
**BudayaNusa AI** adalah aplikasi chatbot edukasi interaktif berbasis web yang dikembangkan dari *starter template* Streamlit-LangChain dengan peningkatan arsitektur berupa **Retrieval-Augmented Generation (RAG - FAISS)**, **Function Calling / Tool Use (Web Search & Knowledge Retrieval)**, serta dukungan **Multimodal Vision** untuk membaca poster pameran seni.

## ✨ Fitur Utama & Improvement dari Starter Code
1. **RAG Knowledge Base (FAISS + `gemini-embedding-001`)**: Menjawab pertanyaan seputar 10 Objek Pemajuan Kebudayaan (UU No. 5/2017), Warisan Budaya Takbenda UNESCO, filosofi kesenian daerah, dan etika kunjungan museum berdasarkan dokumen pedoman resmi.
2. **Function Calling / Agent Tools**:
   - `cari_pengetahuan_seni_budaya`: Mengambil konteks faktual dari indeks vektor FAISS.
   - `cari_agenda_budaya_web`: Menelusuri jadwal festival budaya dan pameran seni terkini melalui DuckDuckGo Search (`ddgs`).
3. **Multimodal Poster & Karya Seni**: Pengguna dapat mengunggah foto poster pameran atau karya seni di sidebar untuk diekstrak jadwal, lokasi, maupun deskripsinya.
4. **Guardrails 6 Kategori Pengujian UAS**: Penanganan khusus untuk *Basic Query*, *Contextual Question*, *Multi-turn Conversation*, *Ambiguous Question* (meminta klarifikasi), *Out-of-Domain Question* (menolak sopan topik di luar seni budaya), dan *Knowledge Limitation* (tidak berhalusinasi).

## 🚀 Cara Menjalankan Secara Lokal
1. Instal dependensi:
   ```bash
   pip install -r requirements.txt
   ```
2. Salin `.env.sample` menjadi `.env` dan isi `GEMINI_API_KEY` Anda:
   ```bash
   cp .env.example .env
   ```
3. Jalankan aplikasi web Streamlit:
   ```bash
   streamlit run app.py
   ```

## ☁️ Cara Deploy ke Streamlit Community Cloud (Untuk Bonus +5 Poin)
1. Unggah `app.py`, `requirements.txt`, `README.md`, folder `knowledge_base/`, dan `faiss_seni_budaya_db/` ke repositori GitHub. Pastikan `.env` dan virtualenv (`venv/`) tidak ikut terunggah.
2. Buka [share.streamlit.io](https://share.streamlit.io) dan login dengan akun GitHub.
3. Klik **New app**, pilih repositori Anda, dan atur **Main file path** ke `app.py`.
4. Klik **Advanced settings** → pada bagian **Secrets**, masukkan API key Anda (jangan menambahkannya ke repositori):
   ```toml
   GEMINI_API_KEY = "your-gemini-api-key"
   ```
5. Klik **Deploy!** dan salin tautan aplikasi yang aktif untuk dikumpulkan.
