import random
import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    """Membaca teks dokumen input secara dua arah (Bidirectional GRU)."""

    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int, num_layers: int, dropout: float, pad_idx: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.gru = nn.GRU(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        # Proyeksi hidden state dari 2 arah (forward + backward) ke dimensi decoder
        self.fc_hidden = nn.Linear(hidden_dim * 2, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src: torch.Tensor):
        # src: [batch_size, src_len]
        embedded = self.dropout(self.embedding(src))  # [batch_size, src_len, embed_dim]
        outputs, hidden = self.gru(embedded)
        # outputs: [batch_size, src_len, hidden_dim * 2]
        # hidden: [num_layers * 2, batch_size, hidden_dim]

        # Gabungkan forward & backward hidden state pada setiap layer
        # Ambil pasangan layer forward (0, 2, ...) dan backward (1, 3, ...)
        forward_hidden = hidden[0:hidden.size(0):2]
        backward_hidden = hidden[1:hidden.size(0):2]
        combined_hidden = torch.cat((forward_hidden, backward_hidden), dim=2)  # [num_layers, batch_size, hidden_dim * 2]

        decoder_init_hidden = torch.tanh(self.fc_hidden(combined_hidden))  # [num_layers, batch_size, hidden_dim]
        return outputs, decoder_init_hidden


class BahdanauAttention(nn.Module):
    """Mekanisme Attention untuk menentukan kata dokumen mana yang paling relevan di setiap langkah ringkasan."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attn = nn.Linear((hidden_dim * 2) + hidden_dim, hidden_dim)
        self.v = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, decoder_hidden: torch.Tensor, encoder_outputs: torch.Tensor, mask: torch.Tensor):
        # decoder_hidden: [batch_size, hidden_dim] (top layer hidden state)
        # encoder_outputs: [batch_size, src_len, hidden_dim * 2]
        # mask: [batch_size, src_len] (1 untuk token valid, 0 untuk <PAD>)
        src_len = encoder_outputs.shape[1]

        # Ulangi decoder_hidden sebanyak src_len kali
        hidden_expanded = decoder_hidden.unsqueeze(1).repeat(1, src_len, 1)  # [batch_size, src_len, hidden_dim]

        energy = torch.tanh(self.attn(torch.cat((hidden_expanded, encoder_outputs), dim=2)))  # [batch_size, src_len, hidden_dim]
        attention_scores = self.v(energy).squeeze(2)  # [batch_size, src_len]

        # Abaikan posisi <PAD> dengan nilai sangat kecil sebelum softmax
        attention_scores = attention_scores.masked_fill(mask == 0, -1e10)
        return F.softmax(attention_scores, dim=1)  # [batch_size, src_len]


class Decoder(nn.Module):
    """Menghasilkan kata demi kata ringkasan berdasarkan context vector dari Attention."""

    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int, num_layers: int, dropout: float, pad_idx: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.attention = BahdanauAttention(hidden_dim)

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.gru = nn.GRU(
            (hidden_dim * 2) + embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc_out = nn.Linear((hidden_dim * 2) + hidden_dim + embed_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_token: torch.Tensor, hidden: torch.Tensor, encoder_outputs: torch.Tensor, mask: torch.Tensor):
        # input_token: [batch_size]
        # hidden: [num_layers, batch_size, hidden_dim]
        input_token = input_token.unsqueeze(1)  # [batch_size, 1]
        embedded = self.dropout(self.embedding(input_token))  # [batch_size, 1, embed_dim]

        # Hitung bobot attention menggunakan hidden state lapisan paling atas
        attn_weights = self.attention(hidden[-1], encoder_outputs, mask)  # [batch_size, src_len]
        attn_weights = attn_weights.unsqueeze(1)  # [batch_size, 1, src_len]

        # Hitung context vector sebagai rata-rata tertimbang dari encoder_outputs
        context = torch.bmm(attn_weights, encoder_outputs)  # [batch_size, 1, hidden_dim * 2]

        # Gabungkan embedding kata saat ini dengan context vector
        gru_input = torch.cat((embedded, context), dim=2)  # [batch_size, 1, embed_dim + hidden_dim * 2]
        output, hidden = self.gru(gru_input, hidden)

        # Prediksi probabilitas kata berikutnya di seluruh vocabulary
        embedded_sq = embedded.squeeze(1)
        output_sq = output.squeeze(1)
        context_sq = context.squeeze(1)

        prediction = self.fc_out(torch.cat((output_sq, context_sq, embedded_sq), dim=1))  # [batch_size, vocab_size]
        return prediction, hidden, attn_weights.squeeze(1)


class Seq2SeqSummarizer(nn.Module):
    """Model lengkap Encoder-Decoder dengan Attention untuk Document Summarization."""

    def __init__(self, encoder: Encoder, decoder: Decoder, pad_idx: int, sos_idx: int, eos_idx: int, device: torch.device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.pad_idx = pad_idx
        self.sos_idx = sos_idx
        self.eos_idx = eos_idx
        self.device = device

    def create_mask(self, src: torch.Tensor) -> torch.Tensor:
        return (src != self.pad_idx).to(self.device)

    def forward(self, src: torch.Tensor, trg: torch.Tensor, teacher_forcing_ratio: float = 0.5) -> torch.Tensor:
        # src: [batch_size, src_len]
        # trg: [batch_size, trg_len]
        batch_size = src.shape[0]
        trg_len = trg.shape[1]
        vocab_size = self.decoder.vocab_size

        outputs = torch.zeros(batch_size, trg_len, vocab_size, device=self.device)

        encoder_outputs, hidden = self.encoder(src)
        mask = self.create_mask(src)

        # Input pertama ke decoder selalu token <SOS>
        decoder_input = trg[:, 0]

        for t in range(1, trg_len):
            prediction, hidden, _ = self.decoder(decoder_input, hidden, encoder_outputs, mask)
            outputs[:, t, :] = prediction

            # Tentukan apakah menggunakan kata target asli (teacher forcing) atau hasil prediksi sendiri
            use_teacher_force = random.random() < teacher_forcing_ratio
            top1 = prediction.argmax(1)
            decoder_input = trg[:, t] if use_teacher_force else top1

        return outputs

    @torch.no_grad()
    def generate_summary(self, src: torch.Tensor, max_len: int, unk_idx: int = 3, min_len: int = 8) -> list:
        """Inferensi autoregresif dengan pencegahan <UNK> dan anti-pengulangan kata."""
        self.eval()
        encoder_outputs, hidden = self.encoder(src)
        mask = self.create_mask(src)

        decoder_input = torch.tensor([self.sos_idx], dtype=torch.long, device=self.device)
        generated_ids = []

        for step in range(max_len):
            prediction, hidden, _ = self.decoder(decoder_input, hidden, encoder_outputs, mask)

            # Blokir token <PAD>, <SOS>, dan <UNK>
            prediction[:, self.pad_idx] = -1e10
            prediction[:, self.sos_idx] = -1e10
            prediction[:, unk_idx] = -1e10

            # Jangan izinkan berhenti (<EOS>) sebelum panjang minimal
            if step < min_len:
                prediction[:, self.eos_idx] = -1e10

            # Terapkan Repetition Penalty agar tidak mengulang kata/koma yang sama
            for prev_id in set(generated_ids):
                if prediction[:, prev_id] > 0:
                    prediction[:, prev_id] /= 1.8
                else:
                    prediction[:, prev_id] *= 1.8

            # Larang mutlak kata yang persis sama muncul berturut-turut
            if generated_ids:
                prediction[:, generated_ids[-1]] = -1e10

            predicted_id = prediction.argmax(1).item()

            if predicted_id == self.eos_idx:
                break

            generated_ids.append(predicted_id)
            decoder_input = torch.tensor([predicted_id], dtype=torch.long, device=self.device)

        return generated_ids