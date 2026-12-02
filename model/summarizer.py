import os
import re
import sys
import math
from collections import Counter
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from model.architecture import Encoder, Decoder, Seq2SeqSummarizer
from utils.text_cleaner import Vocabulary, tokenize


class DocumentSummarizerEngine:
    """Engine inferensi hybrid (Seq2Seq Neural Network + Sentence Scoring From Scratch)."""

    def __init__(self, model_path: str = config.BEST_MODEL_PATH):
        self.device = config.DEVICE
        self.vocab = Vocabulary()
        self.vocab.load()

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"File bobot model tidak ditemukan di {model_path}. "
                "Jalankan 'python model/train.py' terlebih dahulu."
            )

        checkpoint = torch.load(model_path, map_location=self.device)

        vocab_size = checkpoint.get("vocab_size", len(self.vocab.word2idx))
        embed_dim = checkpoint.get("embedding_dim", config.EMBEDDING_DIM)
        hidden_dim = checkpoint.get("hidden_dim", config.HIDDEN_DIM)
        num_layers = checkpoint.get("num_layers", config.NUM_LAYERS)
        dropout = checkpoint.get("dropout", config.DROPOUT)

        encoder = Encoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            pad_idx=config.PAD_IDX,
        )
        decoder = Decoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            pad_idx=config.PAD_IDX,
        )

        self.model = Seq2SeqSummarizer(
            encoder=encoder,
            decoder=decoder,
            pad_idx=config.PAD_IDX,
            sos_idx=config.SOS_IDX,
            eos_idx=config.EOS_IDX,
            device=self.device,
        ).to(self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        self.trained_epoch = checkpoint.get("epoch", "?")
        self.val_loss = checkpoint.get("val_loss", 0.0)

    def _summarize_single_chunk(self, text: str) -> str:
        """Meringkas satu potongan teks menggunakan model Seq2Seq Attention."""
        src_ids = self.vocab.encode(text, max_len=config.MAX_SOURCE_LEN, add_special_tokens=True)
        src_tensor = torch.tensor([src_ids], dtype=torch.long, device=self.device)
        generated_ids = self.model.generate_summary(
            src_tensor,
            max_len=config.MAX_TARGET_LEN,
            unk_idx=config.UNK_IDX,
            min_len=8,
        )
        decoded = self.vocab.decode(generated_ids)
        # Bersihkan tanda baca ganda jika masih tersisa
        decoded = re.sub(r"([.,!?;:])\1+", r"\1", decoded)
        return decoded

    def _extractive_fallback(self, raw_text: str, num_sentences: int = 4) -> str:
        """Peringkas berbasis frekuensi kata (TF scoring) dari nol untuk dokumen Bahasa Indonesia / teknis."""
        # Rapikan spasi/enter berlebih dari hasil ekstraksi PDF
        normalized_text = re.sub(r"\s+", " ", raw_text).strip()
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", normalized_text) if len(s.split()) >= 6]

        if not sentences:
            return normalized_text[:400] + ("..." if len(normalized_text) > 400 else "")

        stopwords = {
            "yang", "dan", "di", "ke", "dari", "pada", "untuk", "dengan", "adalah",
            "ini", "itu", "atau", "juga", "dalam", "akan", "oleh", "sebagai", "bahwa",
            "tidak", "dapat", "merupakan", "tersebut", "jika", "maka", "soal", "jawaban",
            "the", "and", "of", "to", "in", "a", "is", "for", "on", "with", "as", "by"
        }

        all_words = [w for w in tokenize(normalized_text) if w.isalpha() and len(w) >= 3 and w not in stopwords]
        if not all_words:
            return " ".join(sentences[:num_sentences])

        freq = Counter(all_words)
        max_freq = max(freq.values())
        for w in freq:
            freq[w] /= max_freq

        scored_sentences = []
        for idx, sent in enumerate(sentences):
            words = [w for w in tokenize(sent) if w.isalpha() and len(w) >= 3 and w not in stopwords]
            if len(words) < 3:
                continue
            score = sum(freq.get(w, 0) for w in words) / math.sqrt(len(words))
            scored_sentences.append((score, idx, sent))

        if not scored_sentences:
            return " ".join(sentences[:num_sentences])

        top_sentences = sorted(scored_sentences, key=lambda x: x[0], reverse=True)[:num_sentences]
        top_sentences.sort(key=lambda x: x[1])
        return " ".join(s[2] for s in top_sentences)

    def summarize(self, full_text: str) -> dict:
        """Meringkas teks pendek maupun dokumen panjang secara otomatis."""
        tokens = tokenize(full_text)
        total_words = len(tokens)

        if total_words == 0:
            return {
                "summary": "Teks tidak memiliki kata yang valid untuk diringkas.",
                "original_words": 0,
                "summary_words": 0,
                "compression_ratio": "0%",
            }

        # Hanya hitung kata alfabet >= 3 huruf agar variabel p, q, angka, & tanda baca tidak mengecoh deteksi
        alpha_words = [tok for tok in tokens if tok.isalpha() and len(tok) >= 3]
        known_words = sum(1 for tok in alpha_words if tok in self.vocab.word2idx)
        known_ratio = known_words / max(len(alpha_words), 1)

        if known_ratio >= 0.65 and len(alpha_words) >= 10:
            # Dokumen cocok dengan vocabulary model Seq2Seq (Bahasa Inggris)
            chunk_size = config.MAX_SOURCE_LEN - 2
            chunks = [
                " ".join(tokens[i : i + chunk_size])
                for i in range(0, total_words, chunk_size)
            ]
            chunk_summaries = []
            for chunk in chunks[:3]:
                part_summary = self._summarize_single_chunk(chunk)
                if part_summary:
                    chunk_summaries.append(part_summary)
            final_summary = " ".join(chunk_summaries).strip()
        else:
            # Dokumen menggunakan Bahasa Indonesia / istilah khusus
            final_summary = self._extractive_fallback(full_text, num_sentences=4)

        summary_words = len(final_summary.split())
        ratio = round((1 - (summary_words / max(total_words, 1))) * 100, 1)

        return {
            "summary": final_summary,
            "original_words": total_words,
            "summary_words": summary_words,
            "compression_ratio": f"{max(ratio, 0)}%",
        }