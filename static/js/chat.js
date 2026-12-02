const chatForm = document.getElementById("chatForm");
const chatMessages = document.getElementById("chatMessages");
const textInput = document.getElementById("textInput");
const fileInput = document.getElementById("fileInput");
const attachBtn = document.getElementById("attachBtn");
const filePreviewBar = document.getElementById("filePreviewBar");
const selectedFileName = document.getElementById("selectedFileName");
const removeFileBtn = document.getElementById("removeFileBtn");
const sendBtn = document.getElementById("sendBtn");

function getCurrentTime() {
    const now = new Date();
    return now.toLocaleTimeString("id-ID", { hour: "2-digit", minute: "2-digit" });
}

function appendMessage(sender, htmlContent) {
    const msgDiv = document.createElement("div");
    msgDiv.className = `message ${sender}-message`;

    msgDiv.innerHTML = `
        <div class="message-bubble">${htmlContent}</div>
        <span class="message-time">${getCurrentTime()}</span>
    `;

    chatMessages.appendChild(msgDiv);
    chatMessages.scrollTop = chatMessages.scrollHeight;
    return msgDiv;
}

attachBtn.addEventListener("click", () => {
    fileInput.click();
});

fileInput.addEventListener("change", () => {
    if (fileInput.files.length > 0) {
        selectedFileName.textContent = `📄 ${fileInput.files[0].name}`;
        filePreviewBar.classList.remove("hidden");
    }
});

removeFileBtn.addEventListener("click", () => {
    fileInput.value = "";
    filePreviewBar.classList.add("hidden");
});

textInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        chatForm.dispatchEvent(new Event("submit"));
    }
});

chatForm.addEventListener("submit", async (e) => {
    e.preventDefault();

    const text = textInput.value.trim();
    const file = fileInput.files[0];

    if (!text && !file) return;

    if (file) {
        appendMessage("user", `<p><strong>Dokumen diunggah:</strong> ${file.name}</p>`);
    } else {
        const preview = text.length > 250 ? text.substring(0, 250) + "..." : text;
        appendMessage("user", `<p>${preview}</p>`);
    }

    const formData = new FormData();
    if (file) formData.append("document", file);
    if (text) formData.append("text", text);

    textInput.value = "";
    fileInput.value = "";
    filePreviewBar.classList.add("hidden");
    sendBtn.disabled = true;

    const loadingMsg = appendMessage("bot", `<p><em>Sedang membaca & menyusun ringkasan...</em></p>`);

    try {
        const response = await fetch("/api/summarize", {
            method: "POST",
            body: formData,
        });

        const result = await response.json();
        loadingMsg.remove();

        if (result.status === "success") {
            const d = result.data;
            let statsHtml = "";
            if (d.summary_words > 0) {
                statsHtml = `
                    <div class="summary-stats">
                        <span>Kata Asli: ${d.original_words}</span>
                        <span>Ringkasan: ${d.summary_words} kata</span>
                        <span>Kompresi: ${d.compression_ratio}</span>
                    </div>
                `;
            }

            appendMessage(
                "bot",
                `<p><strong>Hasil Ringkasan:</strong></p><p>${d.summary}</p>${statsHtml}`
            );
        } else {
            appendMessage("bot", `<p style="color:#f87171;">⚠️ ${result.message}</p>`);
        }
    } catch (err) {
        loadingMsg.remove();
        appendMessage("bot", `<p style="color:#f87171;">⚠️ Gagal terhubung ke server Flask.</p>`);
    } finally {
        sendBtn.disabled = false;
    }
});