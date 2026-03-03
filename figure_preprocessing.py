"""
figure_processor1_fixed.py
--------------------------
Rebuilds a GPT-4o-compatible multimodal FAISS index for figure-based questions.
✅ Uses the new OpenAI SDK (client.embeddings.create)
✅ Corrects figure paths
✅ Produces 3072-d embeddings with text-embedding-3-large
"""

import os
import json
import base64
import faiss
import numpy as np
import time
from PIL import Image
from dotenv import load_dotenv
from openai import OpenAI

# ================================================================
# Load environment + API key
# ================================================================
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError("❌ OPENAI_API_KEY not found in .env file")

client = OpenAI(api_key=api_key)

# ================================================================
# Config
# ================================================================
# ✅ Update this to match your actual folder with extracted figures
BASE_IMAGE_PATH = r"G:\My Drive\MCQ-Gen-AI\HumeraAI\MCQ-GEN-AI\extracted_figures"

QUESTIONS_FILE = "cleaned_questions_with_figures.json"
INDEX_PATH = "faiss_index_gpt4o.idx"
METADATA_PATH = "metadata_gpt4o.json"
EMBEDDING_MODEL = "text-embedding-3-large"

# ================================================================
# Utility Functions
# ================================================================
def load_questions_data(file_path: str):
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        print(f"📘 Loaded {len(data)} questions.")
        return data
    except Exception as e:
        print(f"❌ Error loading questions: {e}")
        return []


def fix_image_path(image_path: str) -> str | None:
    """Ensure valid absolute path for the given image file."""
    if not image_path:
        return None

    fixed_path = image_path.replace("\\", os.sep)
    # Prefer images from the `extracted_figures` folder (metadata may reference either)
    fixed_path = fixed_path.replace("extracted_images", "extracted_figures")


    if not os.path.isabs(fixed_path):
        fixed_path = os.path.join(BASE_IMAGE_PATH, os.path.basename(fixed_path))

    if os.path.exists(fixed_path):
        return os.path.abspath(fixed_path)
    else:
        print(f"[WARN] Missing image: {fixed_path}")
        return None


def encode_image_to_base64(image_path: str) -> str | None:
    """Return base64-encoded image data."""
    try:
        with Image.open(image_path) as img:
            img = img.convert("RGB")
            img.thumbnail((1024, 1024))
            from io import BytesIO
            buf = BytesIO()
            img.save(buf, format="JPEG", quality=90)
            return base64.b64encode(buf.getvalue()).decode("utf-8")
    except Exception as e:
        print(f"[WARN] Error encoding image {image_path}: {e}")
        return None


def get_text_embedding(text: str) -> np.ndarray:
    """Generate 3072-d normalized embedding using new API syntax."""
    try:
        resp = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=text
        )
        emb = np.array(resp.data[0].embedding, dtype=np.float32)
        emb /= np.linalg.norm(emb)
        return emb
    except Exception as e:
        print(f"❌ Embedding error: {e}")
        return np.zeros(3072, dtype=np.float32)


# ================================================================
# Core Processing
# ================================================================
def create_chunks_with_figures(questions_data):
    """Create aligned question–figure chunks."""
    chunks = []
    for item in questions_data:
        fig_path = fix_image_path(item.get("figure_image"))
        chunk = {
            "question_id": item.get("question_id"),
            "text": item.get("text", ""),
            "figure_ref": item.get("figure_ref"),
            "figure_image": fig_path,
            "original_image_path": item.get("figure_image"),
            "chunk_type": "question_with_figure" if fig_path else "text_only",
        }
        chunks.append(chunk)
    return chunks


def build_faiss_index(chunks):
    """Create FAISS index using OpenAI embeddings."""
    embeddings = []
    metadata = []

    print(f"\n🚀 Building FAISS index with {EMBEDDING_MODEL} (3072-d)...")

    for i, ch in enumerate(chunks, start=1):
        text = ch["text"]
        emb = get_text_embedding(text)
        embeddings.append(emb)
        meta = ch.copy()
        metadata.append(meta)
        if i % 5 == 0:
            print(f"  Processed {i}/{len(chunks)} chunks...")
            time.sleep(1)  # gentle rate limiting

    embeddings = np.array(embeddings, dtype="float32")
    faiss.normalize_L2(embeddings)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    print(f"✅ FAISS index built — dimension={embeddings.shape[1]}, count={len(embeddings)}")
    return index, metadata


def save_index(index, metadata):
    """Save FAISS index + metadata JSON."""
    faiss.write_index(index, INDEX_PATH)
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"\n💾 Saved index → {INDEX_PATH}")
    print(f"💾 Saved metadata → {METADATA_PATH}")


# ================================================================
# Main Entry
# ================================================================
def main():
    print("🤖 Rebuilding GPT-4o Multimodal RAG Index")
    print("=========================================\n")

    if not os.path.exists(BASE_IMAGE_PATH):
        print(f"⚠️  Warning: Image folder missing → {BASE_IMAGE_PATH}")

    data = load_questions_data(QUESTIONS_FILE)
    if not data:
        print("❌ No questions to process.")
        return

    # Create chunks + fix figure paths
    chunks = create_chunks_with_figures(data)
    with_fig = [c for c in chunks if c["figure_image"]]
    no_fig = [c for c in chunks if not c["figure_image"]]

    print(f"\n📦 Total Chunks: {len(chunks)}")
    print(f"🖼️  With Figures: {len(with_fig)}")
    print(f"📝 Text Only: {len(no_fig)}")

    # Build FAISS
    index, metadata = build_faiss_index(chunks)

    # Save
    save_index(index, metadata)

    print("\n✅ Rebuild complete! You can now run:")
    print("   python figure_llm_final.py")


if __name__ == "__main__":
    main()
