import os
import sys
import math
import time
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from model.architecture import Encoder, Decoder, Seq2SeqSummarizer
from model.dataset_loader import get_dataloaders

LAST_CHECKPOINT_PATH = os.path.join(config.SAVED_WEIGHTS_DIR, "last_checkpoint.pt")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_one_epoch(model: nn.Module, loader, optimizer, criterion, clip: float) -> float:
    model.train()
    epoch_loss = 0.0

    progress_bar = tqdm(loader, desc="Training", leave=False)
    for src, trg in progress_bar:
        src = src.to(config.DEVICE)
        trg = trg.to(config.DEVICE)

        optimizer.zero_grad()
        output = model(src, trg, teacher_forcing_ratio=config.TEACHER_FORCING_RATIO)

        output_dim = output.shape[-1]
        output = output[:, 1:, :].contiguous().view(-1, output_dim)
        trg = trg[:, 1:].contiguous().view(-1)

        loss = criterion(output, trg)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()

        epoch_loss += loss.item()
        progress_bar.set_postfix(loss=f"{loss.item():.4f}")

    return epoch_loss / len(loader)


@torch.no_grad()
def evaluate_one_epoch(model: nn.Module, loader, criterion) -> float:
    model.eval()
    epoch_loss = 0.0

    for src, trg in loader:
        src = src.to(config.DEVICE)
        trg = trg.to(config.DEVICE)

        output = model(src, trg, teacher_forcing_ratio=0.0)

        output_dim = output.shape[-1]
        output = output[:, 1:, :].contiguous().view(-1, output_dim)
        trg = trg[:, 1:].contiguous().view(-1)

        loss = criterion(output, trg)
        epoch_loss += loss.item()

    return epoch_loss / len(loader)


def main():
    print("=" * 60)
    print("[INFO] Memulai / Melanjutkan Training Model Summarization")
    print(f"[INFO] Device yang digunakan : {config.DEVICE}")
    print("=" * 60)

    train_loader, val_loader, vocab = get_dataloaders()
    vocab_size = len(vocab.word2idx)
    print(f"[INFO] Ukuran Vocabulary     : {vocab_size} kata")

    encoder = Encoder(
        vocab_size=vocab_size,
        embed_dim=config.EMBEDDING_DIM,
        hidden_dim=config.HIDDEN_DIM,
        num_layers=config.NUM_LAYERS,
        dropout=config.DROPOUT,
        pad_idx=config.PAD_IDX,
    )
    decoder = Decoder(
        vocab_size=vocab_size,
        embed_dim=config.EMBEDDING_DIM,
        hidden_dim=config.HIDDEN_DIM,
        num_layers=config.NUM_LAYERS,
        dropout=config.DROPOUT,
        pad_idx=config.PAD_IDX,
    )

    model = Seq2SeqSummarizer(
        encoder=encoder,
        decoder=decoder,
        pad_idx=config.PAD_IDX,
        sos_idx=config.SOS_IDX,
        eos_idx=config.EOS_IDX,
        device=config.DEVICE,
    ).to(config.DEVICE)

    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    criterion = nn.CrossEntropyLoss(ignore_index=config.PAD_IDX)

    start_epoch = 1
    best_val_loss = float("inf")

    # Cek apakah ada checkpoint sebelumnya untuk melanjutkan training
    resume_path = None
    if os.path.exists(LAST_CHECKPOINT_PATH):
        resume_path = LAST_CHECKPOINT_PATH
    elif os.path.exists(config.BEST_MODEL_PATH):
        resume_path = config.BEST_MODEL_PATH

    if resume_path:
        print(f"[RESUME] Memuat checkpoint dari: {resume_path}")
        checkpoint = torch.load(resume_path, map_location=config.DEVICE)
        model.load_state_dict(checkpoint["model_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint.get("epoch", 0) + 1
        best_val_loss = checkpoint.get("best_val_loss", checkpoint.get("val_loss", float("inf")))
        print(f"[RESUME] Melanjutkan dari Epoch {start_epoch:02d} (Best Val Loss: {best_val_loss:.4f})")
    else:
        print(f"[INFO] Total Parameter Model : {count_parameters(model):,}")

    print("-" * 60)

    if start_epoch > config.NUM_EPOCHS:
        print(f"[INFO] Target {config.NUM_EPOCHS} epoch sudah tercapai! Ubah NUM_EPOCHS di config.py jika ingin menambah epoch.")
        return

    for epoch in range(start_epoch, config.NUM_EPOCHS + 1):
        start_time = time.time()

        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, config.CLIP_GRAD)
        val_loss = evaluate_one_epoch(model, val_loader, criterion)

        elapsed = time.time() - start_time
        mins = int(elapsed // 60)
        secs = int(elapsed % 60)

        train_ppl = math.exp(min(train_loss, 20))
        val_ppl = math.exp(min(val_loss, 20))

        print(
            f"Epoch [{epoch:02d}/{config.NUM_EPOCHS:02d}] ({mins}m {secs}s) | "
            f"Train Loss: {train_loss:.4f} (PPL: {train_ppl:.2f}) | "
            f"Val Loss: {val_loss:.4f} (PPL: {val_ppl:.2f})"
        )

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_loss,
            "best_val_loss": best_val_loss,
            "vocab_size": vocab_size,
            "embedding_dim": config.EMBEDDING_DIM,
            "hidden_dim": config.HIDDEN_DIM,
            "num_layers": config.NUM_LAYERS,
            "dropout": config.DROPOUT,
        }

        # Selalu simpan checkpoint terakhir tiap selesai 1 epoch agar aman di-stop kapan saja
        torch.save(checkpoint, LAST_CHECKPOINT_PATH)

        if is_best:
            torch.save(checkpoint, config.BEST_MODEL_PATH)
            print(f"   --> [SAVED] Model terbaik baru disimpan ke {config.BEST_MODEL_PATH}")

    print("=" * 60)
    print(f"[SELESAI] Training rampung! Best Val Loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    main()