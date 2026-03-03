"""
figure_llm_final.py
-------------------
Fully fixed and ready-to-run version.
Generates MCQs from figure-aware chunks stored in FAISS, including attached images.
"""

import os
import json
import base64
import numpy as np
from pathlib import Path
from dotenv import load_dotenv
import faiss
from PIL import Image
import shutil
from datetime import datetime

# ==========================================================
# ENV + OpenAI Client
# ==========================================================
load_dotenv()

try:
    from openai import OpenAI
except ImportError:
    raise ImportError("Please install OpenAI SDK: pip install openai")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY not found. Add it to your .env file.")

client = OpenAI(api_key=OPENAI_API_KEY)

# ==========================================================
# Paths (point to your existing files)
# ==========================================================
OUTPUT_DIR = Path(".")
FAISS_INDEX_PATH = OUTPUT_DIR / "faiss_index_gpt4o.idx"
METADATA_PATH = OUTPUT_DIR / "metadata_gpt4o.json"
GENERATED_JSON = OUTPUT_DIR / "generated_mcqs.json"
GENERATED_IMAGES_DIR = OUTPUT_DIR / "generated_figures"

# ==========================================================
# Models
# ==========================================================
EMBEDDING_MODEL = "text-embedding-3-large"
LLM_MODEL = "gpt-4o"

# ==========================================================
# Utilities
# ==========================================================

def get_text_embedding(text: str) -> np.ndarray:
    """Return normalized embedding for query text."""
    resp = client.embeddings.create(model=EMBEDDING_MODEL, input=text)
    emb = np.array(resp.data[0].embedding, dtype=np.float32)
    norm = np.linalg.norm(emb)
    return emb / norm if norm > 0 else emb


def load_metadata() -> list:
    """Load stored metadata (must be built by figure_processor1.py)."""
    if not METADATA_PATH.exists():
        raise FileNotFoundError(f"Metadata not found: {METADATA_PATH}")
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def semantic_search(query: str, top_k: int = 3):
    """Return top_k results from FAISS index."""
    if not FAISS_INDEX_PATH.exists():
        raise FileNotFoundError("FAISS index not found. Run figure_processor1.py first.")

    index = faiss.read_index(str(FAISS_INDEX_PATH))
    metadata = load_metadata()
    q_emb = get_text_embedding(query)

    # 🔧 Handle dimension mismatch automatically
    index_dim = index.d
    q_dim = len(q_emb)
    if q_dim != index_dim:
        print(f"[WARN] Embedding dimension mismatch: query={q_dim}, index={index_dim}")
        if q_dim < index_dim:
            q_emb = np.pad(q_emb, (0, index_dim - q_dim), mode="constant")
        else:
            q_emb = q_emb[:index_dim]

    D, I = index.search(q_emb.reshape(1, -1).astype("float32"), top_k)
    results = []
    for dist, idx in zip(D[0].tolist(), I[0].tolist()):
        if 0 <= idx < len(metadata):
            results.append({"meta": metadata[idx], "distance": float(dist)})
    return results


def show_image(image_path: str):
    """Preview image (optional viewer)."""
    try:
        img = Image.open(image_path)
        img.show(title=os.path.basename(image_path))
        print(f"[IMG] Displayed: {image_path}")
    except Exception as e:
        print(f"[WARN] Could not display {image_path}: {e}")

# ==========================================================
# MCQ Generation
# ==========================================================

def generate_mcq_from_chunk(chunk: dict) -> tuple[str, str | None]:
    """Generate an MCQ using text + optional image."""
    question_text = chunk.get("text", "")
    figure_caption = chunk.get("figure_ref", "")
    figure_path = chunk.get("figure_image")
    generated_image_path: str | None = None

    # --- Path correction (we keep original path only for reference) ---
    if figure_path:
        figure_path = figure_path.replace("\\", os.sep)
        figure_path = figure_path.replace("extracted_images", "extracted_figures")
        if not os.path.isabs(figure_path):
            figure_path = os.path.abspath(figure_path)
    else:
        figure_path = None

    # --- Prompt construction ---
    prompt = f"""
You are an expert mechanical engineering exam question generator.

Using the context below, create ONE multiple choice question with:
- exactly 4 options (A–D)
- clearly identified correct answer
- one-line explanation.

Output format:
Q: <question>
A) <option1>
B) <option2>
C) <option3>
D) <option4>
Correct: <A/B/C/D>
Explanation: <one line>

Context:
{question_text}
"""

    if figure_caption:
        prompt += f"\n[Figure Caption]: {figure_caption}\n"

    # We will ask the LLM to also produce a concise image-generation prompt
    # that can be fed to an image-generation model to create a new figure.
    prompt += (
        "\nAdditionally, produce a one-sentence image generation prompt suitable "
        "for creating a clean technical diagram (if a figure is helpful)."
        "\nRespond in JSON with keys: 'mcq' (the MCQ text in the required output format) "
        "and 'image_prompt' (a single string or null). Example: {\"mcq\": \"Q: ...\", \"image_prompt\": \"diagram: ...\"}."
    )

    # --- Call LLM to get MCQ text + an image generation prompt ---
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": "You are a precise MCQ generator for mechanical engineering. Output valid JSON as described."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )

    raw = response.choices[0].message.content.strip()
    mcq_text = None
    image_prompt = None

    # Helper: extract JSON object from model output even if wrapped in code fences
    def _extract_json_from_text(s: str) -> str | None:
        if not s:
            return None
        s2 = s.strip()
        # Remove triple-backtick fences with optional language tag
        if s2.startswith("```"):
            # drop the opening fence line
            first_nl = s2.find("\n")
            if first_nl != -1:
                s2 = s2[first_nl+1:]
        if s2.endswith("```"):
            s2 = s2[: -3]
        # Find first { ... } block
        start = s2.find("{")
        end = s2.rfind("}")
        if start != -1 and end != -1 and end > start:
            return s2[start:end+1]
        return None

    json_str = _extract_json_from_text(raw)
    if json_str:
        try:
            parsed = json.loads(json_str)
            mcq_text = parsed.get("mcq")
            image_prompt = parsed.get("image_prompt")
        except Exception:
            mcq_text = None

    # Fallback: if parsing failed, treat entire raw output as MCQ text
    if mcq_text is None:
        mcq_text = raw

    # If MCQ text is itself wrapped in code fences, strip them for storage
    if isinstance(mcq_text, str):
        mt = mcq_text.strip()
        if mt.startswith("```") and mt.endswith("```"):
            # remove leading fence line
            first_nl = mt.find("\n")
            if first_nl != -1:
                mt = mt[first_nl+1:-3].strip()
        mcq_text = mt

    # If we have an image prompt, try to generate an image using the Images API
    if image_prompt:
        try:
            GENERATED_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
            # Try modern Images API method; some SDKs provide images.generate
            try:
                img_resp = client.images.generate(model="gpt-image-1", prompt=image_prompt, size="1024x1024")
                b64_img = img_resp.data[0].b64_json
            except Exception:
                # Fallback to legacy images.create
                img_resp = client.images.create(prompt=image_prompt, n=1, size="1024x1024", response_format="b64_json")
                b64_img = img_resp.data[0].b64_json

            img_bytes = base64.b64decode(b64_img)
            qid = chunk.get("question_id", "unknown")
            ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
            dest = GENERATED_IMAGES_DIR / f"q{qid}_{ts}.png"
            with open(dest, "wb") as out:
                out.write(img_bytes)
            try:
                generated_image_path = str(dest.relative_to(OUTPUT_DIR))
            except Exception:
                generated_image_path = str(dest)
            print(f"🖼️  Generated image saved: {generated_image_path}")
        except Exception as e:
            print(f"[WARN] Image generation failed: {e}")

    return mcq_text, generated_image_path


# ==========================================================
# MAIN
# ==========================================================

def main():
    print("=== Figure-Aware MCQ Generator (FINAL) ===")
    query = input("Enter your topic or concept (e.g., 'wedge friction diagram'): ").strip()
    top_k = 3

    print("\n🔍 Retrieving relevant chunks from FAISS...")
    try:
        results = semantic_search(query, top_k=top_k)
    except Exception as e:
        print(f"[ERROR] Semantic search failed: {e}")
        return

    if not results:
        print("❌ No results found.")
        return

    # Debug: inspect metadata
    print("\n🔍 Inspecting first search result metadata:")
    try:
        print(json.dumps(results[0]["meta"], indent=2))
    except Exception as e:
        print(f"[WARN] Could not inspect metadata: {e}")

    # Show only chunks with figures
    figure_results = [r for r in results if r["meta"].get("figure_image")]
    if not figure_results:
        print("⚠️  No figure-based chunks found for this query.")
        return

    for i, r in enumerate(figure_results, 1):
        meta = r["meta"]
        print(f"\n--- Result {i} (distance={r['distance']:.4f}) ---")
        print("Question:", meta.get("text", ""))
        print("Figure Ref:", meta.get("figure_ref", ""))
        if meta.get("figure_image"):
            # Ensure we look under `extracted_figures` for images referenced in metadata
            img_path = meta["figure_image"].replace("extracted_images", "extracted_figures")
            img_path = os.path.abspath(img_path)
            print(f"Image Path: {img_path}")
            if os.path.exists(img_path):
                show_image(img_path)

    # Choose first result automatically
    selected = figure_results[0]["meta"]
    print("\n🧠 Generating MCQ using GPT-4o...")
    mcq_output, generated_image = generate_mcq_from_chunk(selected)

    print("\n=== Generated MCQ ===\n")
    print(mcq_output)

    # Save to file
    existing = []
    if GENERATED_JSON.exists():
        raw = GENERATED_JSON.read_text(encoding="utf-8")
        if not raw or raw.strip() == "":
            # Empty file -> treat as no existing entries
            existing = []
        else:
            try:
                existing = json.loads(raw)
                if not isinstance(existing, list):
                    # If file contains a single object, wrap into list
                    existing = [existing]
            except json.JSONDecodeError as e:
                # Malformed JSON: back up the file and continue with empty list
                try:
                    ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
                    bak_path = GENERATED_JSON.with_suffix(f".bak.{ts}")
                    shutil.move(str(GENERATED_JSON), str(bak_path))
                    print(f"[WARN] Backed up malformed {GENERATED_JSON} -> {bak_path}")
                except Exception as be:
                    print(f"[WARN] Could not back up malformed JSON file: {be}")
                existing = []
    existing.append({
        "query": query,
        "question_id": selected.get("question_id", ""),
        "original_figure_image": selected.get("figure_image", ""),
        "generated_figure_image": generated_image,
        "mcq": mcq_output
    })
    GENERATED_JSON.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n✅ MCQ saved to {GENERATED_JSON}")


if __name__ == "__main__":
    main()
