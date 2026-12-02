import os
import torch

# ==========================================
# 1. BASE DIRECTORIES
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")
VOCAB_DIR = os.path.join(DATA_DIR, "vocab")

MODEL_DIR = os.path.join(BASE_DIR, "model")
SAVED_WEIGHTS_DIR = os.path.join(MODEL_DIR, "saved_weights")
UPLOADS_DIR = os.path.join(BASE_DIR, "uploads")

# Otomatis buat folder jika belum ada
for folder in [RAW_DATA_DIR, PROCESSED_DATA_DIR, VOCAB_DIR, SAVED_WEIGHTS_DIR, UPLOADS_DIR]:
    os.makedirs(folder, exist_ok=True)

# ==========================================
# 2. KAGGLE API & DATASET CONFIG
# ==========================================
KAGGLE_API_TOKEN = "KGAT_d6d2c9f8d8d8f22d6d8a015657d728e1"
KAGGLE_DATASET_SLUG = "sunnysai12345/news-summary"
RAW_CSV_FILENAME = "news_summary_more.csv"

# ==========================================
# 3. FILE PATHS
# ==========================================
RAW_DATA_PATH = os.path.join(RAW_DATA_DIR, RAW_CSV_FILENAME)
TRAIN_DATA_PATH = os.path.join(PROCESSED_DATA_DIR, "train.csv")
VAL_DATA_PATH = os.path.join(PROCESSED_DATA_DIR, "val.csv")

WORD2IDX_PATH = os.path.join(VOCAB_DIR, "word2idx.json")
IDX2WORD_PATH = os.path.join(VOCAB_DIR, "idx2word.json")
BEST_MODEL_PATH = os.path.join(SAVED_WEIGHTS_DIR, "best_summarizer.pt")

# ==========================================
# 4. TOKEN & VOCABULARY SETTINGS (RINGAN)
# ==========================================
PAD_TOKEN = "<PAD>"
SOS_TOKEN = "<SOS>"
EOS_TOKEN = "<EOS>"
UNK_TOKEN = "<UNK>"

PAD_IDX = 0
SOS_IDX = 1
EOS_IDX = 2
UNK_IDX = 3

MAX_VOCAB_SIZE = 10000
MIN_WORD_FREQ = 3
MAX_SOURCE_LEN = 80     # Panjang maksimal teks dokumen input (kata)
MAX_TARGET_LEN = 25     # Panjang maksimal teks ringkasan output (kata)

# ==========================================
# 5. MODEL HYPERPARAMETERS (MODE RINGAN)
# ==========================================
EMBEDDING_DIM = 128
HIDDEN_DIM = 128
NUM_LAYERS = 1
DROPOUT = 0.2

# ==========================================
# 6. TRAINING SETTINGS (CEPAT)
# ==========================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 128
LEARNING_RATE = 0.0015
NUM_EPOCHS = 8
TEACHER_FORCING_RATIO = 0.5
CLIP_GRAD = 1.0
MAX_SAMPLES = 8000      # Batas sampel agar training ringan & cepat

# ==========================================
# 7. FLASK WEB SIMULATION SETTINGS
# ==========================================
ALLOWED_EXTENSIONS = {"pdf", "docx", "txt"}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # Maksimal upload 16 MB