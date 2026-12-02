import os
import sys
import re
import json
from collections import Counter
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def clean_text(text: str) -> str:
    """Membersihkan teks mentah menjadi format standar untuk training & inferensi."""
    if not isinstance(text, str):
        return ""
    text = text.lower().strip()
    # Pisahkan tanda baca utama agar menjadi token tersendiri
    text = re.sub(r"([.,!?;:()])", r" \1 ", text)
    # Hapus karakter aneh selain huruf, angka, dan tanda baca dasar
    text = re.sub(r"[^a-z0-9.,!?;:()\s'-]", " ", text)
    # Rapikan spasi berlebih
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> list:
    """Memecah teks bersih menjadi daftar token kata."""
    cleaned = clean_text(text)
    if not cleaned:
        return []
    return cleaned.split(" ")


class Vocabulary:
    """Kelas pembangun kamus kata (word2idx & idx2word) dari nol."""

    def __init__(self):
        self.word2idx = {
            config.PAD_TOKEN: config.PAD_IDX,
            config.SOS_TOKEN: config.SOS_IDX,
            config.EOS_TOKEN: config.EOS_IDX,
            config.UNK_TOKEN: config.UNK_IDX,
        }
        self.idx2word = {
            str(config.PAD_IDX): config.PAD_TOKEN,
            str(config.SOS_IDX): config.SOS_TOKEN,
            str(config.EOS_IDX): config.EOS_TOKEN,
            str(config.UNK_IDX): config.UNK_TOKEN,
        }

    def build_vocab(self, texts: list):
        counter = Counter()
        for text in texts:
            tokens = tokenize(text)
            counter.update(tokens)

        # Ambil kata yang memenuhi frekuensi minimal dan batas MAX_VOCAB_SIZE
        most_common = [
            word for word, freq in counter.most_common(config.MAX_VOCAB_SIZE - 4)
            if freq >= config.MIN_WORD_FREQ
        ]

        for idx, word in enumerate(most_common, start=4):
            self.word2idx[word] = idx
            self.idx2word[str(idx)] = word

        print(f"[OK] Vocabulary selesai dibangun. Total kosakata: {len(self.word2idx)} kata.")

    def save(self):
        with open(config.WORD2IDX_PATH, "w", encoding="utf-8") as f:
            json.dump(self.word2idx, f, ensure_ascii=False, indent=2)
        with open(config.IDX2WORD_PATH, "w", encoding="utf-8") as f:
            json.dump(self.idx2word, f, ensure_ascii=False, indent=2)
        print(f"[OK] Vocabulary disimpan ke:\n     - {config.WORD2IDX_PATH}\n     - {config.IDX2WORD_PATH}")

    def load(self):
        with open(config.WORD2IDX_PATH, "r", encoding="utf-8") as f:
            self.word2idx = json.load(f)
        with open(config.IDX2WORD_PATH, "r", encoding="utf-8") as f:
            self.idx2word = json.load(f)

    def encode(self, text: str, max_len: int, add_special_tokens: bool = True) -> list:
        tokens = tokenize(text)
        if add_special_tokens:
            tokens = tokens[: max_len - 2]
            ids = [config.SOS_IDX] + [
                self.word2idx.get(tok, config.UNK_IDX) for tok in tokens
            ] + [config.EOS_IDX]
        else:
            tokens = tokens[:max_len]
            ids = [self.word2idx.get(tok, config.UNK_IDX) for tok in tokens]

        # Padding hingga panjang max_len
        if len(ids) < max_len:
            ids += [config.PAD_IDX] * (max_len - len(ids))
        return ids

    def decode(self, ids: list) -> str:
        words = []
        for idx in ids:
            idx_str = str(int(idx))
            if idx == config.EOS_IDX:
                break
            if idx in (config.PAD_IDX, config.SOS_IDX):
                continue
            word = self.idx2word.get(idx_str, config.UNK_TOKEN)
            if word != config.UNK_TOKEN:
                words.append(word)

        # Rapikan spasi sebelum tanda baca
        sentence = " ".join(words)
        sentence = re.sub(r"\s+([.,!?;:)])", r"\1", sentence)
        sentence = re.sub(r"(\()\s+", r"\1", sentence)
        return sentence.capitalize()


def prepare_dataset():
    """Memproses dataset mentah Kaggle menjadi train.csv, val.csv, dan file vocab."""
    if not os.path.exists(config.RAW_DATA_PATH):
        raise FileNotFoundError(
            f"File dataset mentah tidak ditemukan di {config.RAW_DATA_PATH}. "
            "Jalankan 'python utils/download_kaggle.py' terlebih dahulu."
        )

    print(f"[INFO] Membaca dataset mentah dari: {config.RAW_DATA_PATH}")
    df = pd.read_csv(config.RAW_DATA_PATH)

    # Dataset news_summary_more.csv memiliki kolom 'text' (dokumen) dan 'headlines' (ringkasan)
    if "text" not in df.columns or "headlines" not in df.columns:
        raise ValueError(f"Kolom tidak sesuai! Kolom yang ditemukan: {list(df.columns)}")

    df = df[["text", "headlines"]].dropna().drop_duplicates()

    if config.MAX_SAMPLES and len(df) > config.MAX_SAMPLES:
        df = df.sample(n=config.MAX_SAMPLES, random_state=42).reset_index(drop=True)

    print("[INFO] Membersihkan teks dokumen & ringkasan...")
    df["clean_text"] = df["text"].apply(clean_text)
    df["clean_summary"] = df["headlines"].apply(clean_text)

    # Buang baris kosong setelah pembersihan
    df = df[(df["clean_text"].str.len() > 20) & (df["clean_summary"].str.len() > 5)].reset_index(drop=True)

    # Bagi data menjadi 90% Train dan 10% Validation
    train_df, val_df = train_test_split(df[["clean_text", "clean_summary"]], test_size=0.1, random_state=42)

    train_df.to_csv(config.TRAIN_DATA_PATH, index=False)
    val_df.to_csv(config.VAL_DATA_PATH, index=False)
    print(f"[OK] Data latih disimpan ({len(train_df)} baris): {config.TRAIN_DATA_PATH}")
    print(f"[OK] Data validasi disimpan ({len(val_df)} baris): {config.VAL_DATA_PATH}")

    # Bangun vocabulary hanya dari data latih agar tidak terjadi data leakage
    vocab = Vocabulary()
    all_train_texts = train_df["clean_text"].tolist() + train_df["clean_summary"].tolist()
    vocab.build_vocab(all_train_texts)
    vocab.save()


if __name__ == "__main__":
    prepare_dataset()