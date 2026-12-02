import os
import sys
import pandas as pd
from rouge_score import rouge_scorer
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from model.summarizer import DocumentSummarizerEngine


def evaluate_rouge(num_samples: int = 100):
    print("=" * 60)
    print("[INFO] Mengevaluasi Model dengan Metrik ROUGE")
    print("=" * 60)

    engine = DocumentSummarizerEngine()
    val_df = pd.read_csv(config.VAL_DATA_PATH).dropna().reset_index(drop=True)
    sample_df = val_df.head(min(num_samples, len(val_df)))

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    r1_scores, r2_scores, rl_scores = [], [], []

    for idx, row in tqdm(sample_df.iterrows(), total=len(sample_df), desc="Evaluasi ROUGE"):
        source_text = str(row["clean_text"])
        reference_summary = str(row["clean_summary"])

        result = engine.summarize(source_text)
        predicted_summary = result["summary"].lower()

        scores = scorer.score(reference_summary, predicted_summary)
        r1_scores.append(scores["rouge1"].fmeasure)
        r2_scores.append(scores["rouge2"].fmeasure)
        rl_scores.append(scores["rougeL"].fmeasure)

    avg_r1 = (sum(r1_scores) / len(r1_scores)) * 100
    avg_r2 = (sum(r2_scores) / len(r2_scores)) * 100
    avg_rl = (sum(rl_scores) / len(rl_scores)) * 100

    print("\n" + "=" * 60)
    print(f"HASIL EVALUASI ({len(sample_df)} Sampel Validasi)")
    print(f"Model Epoch : {engine.trained_epoch} | Val Loss: {engine.val_loss:.4f}")
    print("-" * 60)
    print(f"ROUGE-1 F1  : {avg_r1:.2f}%")
    print(f"ROUGE-2 F1  : {avg_r2:.2f}%")
    print(f"ROUGE-L F1  : {avg_rl:.2f}%")
    print("=" * 60)

    print("\n[CONTOH HASIL RINGKASAN]")
    for i in range(min(3, len(sample_df))):
        src = str(sample_df.loc[i, "clean_text"])
        ref = str(sample_df.loc[i, "clean_summary"])
        pred = engine.summarize(src)["summary"]
        print(f"\n--- Sampel #{i+1} ---")
        print(f"Teks Asli  : {src[:150]}...")
        print(f"Target Asli: {ref}")
        print(f"Prediksi AI: {pred}")


if __name__ == "__main__":
    evaluate_rouge(num_samples=100)