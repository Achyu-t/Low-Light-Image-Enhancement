const history = [];

function loadImage() {
  const file = upload.files[0];
  if (!file) return alert("Please select an image first.");

  const reader = new FileReader();
  reader.onload = () => {
    originalImg.src = reader.result;
    enhancedImg.src = "";
    downloadBtn.style.display = "none";
  };
  reader.readAsDataURL(file);
}

async function enhanceImage() {
  const file = upload.files[0];
  if (!file) return alert("Please upload an image first.");

  const formData = new FormData();
  // Field name MUST match the FastAPI parameter: file: UploadFile = File(...)
  formData.append("file", file);

  loader.style.display = "block";
  enhancedImg.src = "";
  downloadBtn.style.display = "none";

  try {
    const res = await fetch("/enhance", {
      method: "POST",
      body: formData,
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: "Unknown error" }));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }

    const blob = await res.blob();
    const url  = URL.createObjectURL(blob);

    enhancedImg.src = url;
    downloadBtn.style.display = "inline";

    history.push(url);
    addHistory(url);
  } catch (err) {
    alert(`Enhancement failed: ${err.message}`);
    console.error(err);
  } finally {
    loader.style.display = "none";
  }
}

function addHistory(src) {
  const img     = document.createElement("img");
  img.src       = src;
  img.title     = "Click to restore";
  img.onclick   = () => {
    enhancedImg.src           = src;
    downloadBtn.style.display = "inline";
  };
  historyContainer.prepend(img);   // newest first
}

function downloadImage() {
  if (!enhancedImg.src) return;
  const link      = document.createElement("a");
  link.href       = enhancedImg.src;
  link.download   = `enhanced_${Date.now()}.png`;
  link.click();
}
