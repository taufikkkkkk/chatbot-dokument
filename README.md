# DocSum AI — Offline Document Summarizer Chatbot

Aplikasi chatbot peringkas dokumen (`.pdf`, `.docx`, `.txt`) dan teks panjang yang dibangun dari nol menggunakan **PyTorch** (Custom Seq2Seq + Bahdanau Attention) dan **Flask**, dilengkapi *extractive sentence scoring* untuk dokumen berbahasa Indonesia serta mode 100% offline.

## Fitur Utama
- **Custom Seq2Seq + Bahdanau Attention:** Arsitektur encoder-decoder yang dilatih dengan akselerasi GPU NVIDIA CUDA.
- **Hybrid Bilingual Summarization:** Ringkasan abstraktif (Bahasa Inggris) dan ringkasan ekstraktif berbasis pembobotan frekuensi kata (Bahasa Indonesia / dokumen teknis).
- **Multi-Format Document Parser:** Mengekstrak teks dari PDF (termasuk terenkripsi AES), DOCX, dan TXT.
- **100% Offline Capable:** Berjalan lokal melalui `jalankan_chatbot.bat` tanpa internet.

## Cara Menjalankan
1. Instal dependensi: `pip install -r requirements.txt`
2. Jalankan server: `python app.py` atau klik dua kali `jalankan_chatbot.bat`
3. Buka browser ke `http://127.0.0.1:5000`
