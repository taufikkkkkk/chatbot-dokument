import os
import sys
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from utils.text_cleaner import Vocabulary


class SummarizationDataset(Dataset):
    """PyTorch Dataset untuk pasangan teks dokumen dan ringkasan."""

    def __init__(self, csv_path: str, vocab: Vocabulary):
        if not os.path.exists(csv_path):
            raise FileNotFoundError(
                f"File {csv_path} tidak ditemukan. Jalankan 'python utils/text_cleaner.py' terlebih dahulu."
            )
        self.df = pd.read_csv(csv_path).dropna().reset_index(drop=True)
        self.vocab = vocab

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        src_text = str(self.df.loc[idx, "clean_text"])
        trg_text = str(self.df.loc[idx, "clean_summary"])

        src_ids = self.vocab.encode(src_text, max_len=config.MAX_SOURCE_LEN, add_special_tokens=True)
        trg_ids = self.vocab.encode(trg_text, max_len=config.MAX_TARGET_LEN, add_special_tokens=True)

        return (
            torch.tensor(src_ids, dtype=torch.long),
            torch.tensor(trg_ids, dtype=torch.long),
        )


def get_dataloaders():
    """Membuat DataLoader untuk data latih dan validasi."""
    vocab = Vocabulary()
    vocab.load()

    train_dataset = SummarizationDataset(config.TRAIN_DATA_PATH, vocab)
    val_dataset = SummarizationDataset(config.VAL_DATA_PATH, vocab)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        drop_last=False,
    )

    return train_loader, val_loader, vocab