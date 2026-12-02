import os
import sys
import shutil
import glob

# Tambahkan root project ke sys.path agar bisa import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# Set environment variable token Kaggle sebelum import kagglehub
os.environ["KAGGLE_API_TOKEN"] = config.KAGGLE_API_TOKEN

import kagglehub


def download_dataset():
    print(f"[INFO] Mengautentikasi dengan Kaggle API Token...")
    print(f"[INFO] Mengunduh dataset: {config.KAGGLE_DATASET_SLUG} ...")

    try:
        cached_path = kagglehub.dataset_download(config.KAGGLE_DATASET_SLUG)
        print(f"[INFO] Dataset berhasil diunduh ke cache: {cached_path}")

        csv_files = glob.glob(os.path.join(cached_path, "**", "*.csv"), recursive=True)
        if not csv_files:
            raise FileNotFoundError("Tidak ditemukan file .csv di dalam hasil unduhan Kaggle.")

        copied_count = 0
        for file_path in csv_files:
            filename = os.path.basename(file_path)
            dest_path = os.path.join(config.RAW_DATA_DIR, filename)
            shutil.copy2(file_path, dest_path)
            print(f"[OK] File disalin ke: {dest_path}")
            copied_count += 1

        print(f"\n[SELESAI] Total {copied_count} file dataset siap di folder: {config.RAW_DATA_DIR}")

    except Exception as e:
        print(f"[ERROR] Gagal mengunduh dataset dari Kaggle: {e}")
        sys.exit(1)


if __name__ == "__main__":
    download_dataset()