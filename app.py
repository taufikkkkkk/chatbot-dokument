import os
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename

import config
from utils.doc_parser import parse_document
from model.summarizer import DocumentSummarizerEngine

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = config.UPLOADS_DIR
app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH

try:
    summarizer_engine = DocumentSummarizerEngine()
    MODEL_READY = True
    MODEL_ERROR = None
except Exception as e:
    summarizer_engine = None
    MODEL_READY = False
    MODEL_ERROR = str(e)


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in config.ALLOWED_EXTENSIONS


@app.route("/", methods=["GET"])
def index():
    model_info = {
        "ready": MODEL_READY,
        "error": MODEL_ERROR,
        "epoch": summarizer_engine.trained_epoch if MODEL_READY else "-",
        "val_loss": f"{summarizer_engine.val_loss:.4f}" if MODEL_READY else "-",
        "device": str(config.DEVICE).upper(),
    }
    return render_template("index.html", model_info=model_info)


@app.route("/api/summarize", methods=["POST"])
def api_summarize():
    if not MODEL_READY:
        return jsonify({
            "status": "error",
            "message": f"Model belum siap: {MODEL_ERROR}"
        }), 500

    try:
        if "document" in request.files and request.files["document"].filename != "":
            file = request.files["document"]

            if not allowed_file(file.filename):
                return jsonify({
                    "status": "error",
                    "message": "Format file tidak didukung. Unggah file PDF, DOCX, atau TXT."
                }), 400

            filename = secure_filename(file.filename)
            saved_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(saved_path)

            try:
                extracted_text = parse_document(saved_path)
            finally:
                if os.path.exists(saved_path):
                    os.remove(saved_path)

            result = summarizer_engine.summarize(extracted_text)
            return jsonify({
                "status": "success",
                "source_type": "file",
                "filename": filename,
                "preview_text": extracted_text[:300] + ("..." if len(extracted_text) > 300 else ""),
                "data": result,
            })

        user_text = request.form.get("text", "").strip()
        if not user_text:
            return jsonify({
                "status": "error",
                "message": "Silakan ketik/tempel teks atau unggah dokumen terlebih dahulu."
            }), 400

        if len(user_text.split()) < 8:
            return jsonify({
                "status": "success",
                "source_type": "chat",
                "data": {
                    "summary": "Halo! Kirimkan paragraf panjang atau unggah file dokumen (.pdf, .docx, .txt) agar saya buatkan ringkasannya.",
                    "original_words": len(user_text.split()),
                    "summary_words": 0,
                    "compression_ratio": "0%",
                },
            })

        result = summarizer_engine.summarize(user_text)
        return jsonify({
            "status": "success",
            "source_type": "text",
            "data": result,
        })

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": f"Terjadi kesalahan saat memproses dokumen: {str(e)}"
        }), 500


if __name__ == "__main__":
    print("[INFO] Menjalankan Simulasi Chatbot Dokumen di http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=True)