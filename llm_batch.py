# llm_batch.py
import os
import json
import faiss
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from google import genai

# -------------------------------
# Setup
# -------------------------------
load_dotenv()
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY not found in .env")
if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY not found in .env")

openai_client = OpenAI(api_key=OPENAI_API_KEY)
genai_client = genai.Client(api_key=GOOGLE_API_KEY)

# -------------------------------
# Utilities
# -------------------------------


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_embedding(text: str) -> np.ndarray:
    resp = openai_client.embeddings.create(
        model="text-embedding-3-small", input=text)
    emb = np.array(resp.data[0].embedding, dtype=np.float32)
    return emb / np.linalg.norm(emb)


def similarity_search(index_path: str, meta_path: str, query: str, top_k: int = 3):
    index = faiss.read_index(index_path)
    meta = load_json(meta_path)["metadata"]  # metadata list
    emb = get_embedding(query).reshape(1, -1)
    _, I = index.search(emb, top_k)
    return [meta[i] for i in I[0]]

# -------------------------------
# MCQ Generation
# -------------------------------


def generate_mcqs(subject_code: str, unit_name: str, branch: str,
                  provider: str = "openai", num_mcqs: int = 5):
    subj_path = os.path.join(DATA_DIR, branch, f"subjects_units_{branch}.json")
    meta_path = os.path.join(DATA_DIR, branch, f"faiss_metadata_{branch}.json")
    index_path = os.path.join(DATA_DIR, branch, f"faiss_index_{branch}.idx")

    subjects_units = load_json(subj_path)
    subj_entry = subjects_units[subject_code]
    subject_name = subj_entry["subject"]
    syllabus_context = subj_entry["units"][unit_name]

    query = f"{subject_name} {unit_name}"
    context_chunks = similarity_search(index_path, meta_path, query, top_k=3)
    questions_text = "\n\n".join([c["chunk"] for c in context_chunks])

    prompt = f"""
You are an expert exam question setter.
Generate {num_mcqs} multiple-choice questions with 4 options each for the subject "{subject_name}" ({subject_code}), unit "{unit_name}".

Each MCQ must be a JSON object with keys:
- "question"
- "options" (list of 4 choices)
- "answer" (the correct option)

Context:
Syllabus:
{syllabus_context}

Previous Questions:
{questions_text}

Output must be a JSON list.
"""

    if provider == "openai":
        resp = openai_client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "Return valid JSON only."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.7,
        )
        result = resp.choices[0].message.content.strip()
    else:  # Gemini
        model = genai.GenerativeModel("gemini-pro")
        resp = model.generate_content(prompt)
        result = resp.text.strip()

    if result.startswith("```json"):
        result = result[len("```json"):].strip()
    if result.endswith("```"):
        result = result.rsplit("```", 1)[0].strip()

    return json.loads(result)

# -------------------------------
# CLI Flow
# -------------------------------


def main():
    # 1. Branch selection
    branches = {"1": "CE", "2": "CSE"}
    print("\nSelect Branch:")
    for k, v in branches.items():
        print(f"{k}. {v}")
    branch = branches.get(input("Choice: ").strip())
    if not branch:
        return print("❌ Invalid branch")

    # 2. Year/Semester selection
    year_sem_map = {
        "1": "1st Year - 1st Sem", "2": "1st Year - 2nd Sem",
        "3": "2nd Year - 1st Sem", "4": "2nd Year - 2nd Sem",
        "5": "3rd Year - 1st Sem", "6": "3rd Year - 2nd Sem",
        "7": "4th Year - 1st Sem", "8": "4th Year - 2nd Sem",
    }
    print("\nSelect Year & Semester:")
    for k, v in year_sem_map.items():
        print(f"{k}. {v}")
    year_sem = input("Choice: ").strip()
    if year_sem not in year_sem_map:
        return print("❌ Invalid year/sem")

    # 3. Load subjects for this year/sem
    subj_path = os.path.join(DATA_DIR, branch, f"subjects_units_{branch}.json")
    subjects_units = load_json(subj_path)
    subjects_for_sem = {
        c: d for c, d in subjects_units.items() if d.get("year_sem") == year_sem}
    if not subjects_for_sem:
        return print("❌ No subjects found")

    codes = list(subjects_for_sem.keys())
    print(f"\nSubjects in {year_sem_map[year_sem]} ({branch}):")
    for i, code in enumerate(codes, 1):
        print(f"{i}. {subjects_for_sem[code]['subject']} ({code})")
    subj_choice = int(input("Subject choice: ").strip())
    subject_code = codes[subj_choice - 1]

    # 4. Unit selection
    units = list(subjects_units[subject_code]["units"].keys())
    print("\nSelect Unit:")
    for i, u in enumerate(units, 1):
        print(f"{i}. {u}")
    print(f"{len(units)+1}. All Units")
    unit_choice = int(input("Unit choice: ").strip())

    # 5. Engine selection
    engine = input("\nUse Gemini or OpenAI? (g/o): ").strip().lower()
    provider = "openai" if engine == "o" else "google"

    # 6. Generate MCQs
    if unit_choice == len(units) + 1:
        for unit_name in units:
            print(f"\n🔹 Generating MCQs for {unit_name}...\n")
            mcqs = generate_mcqs(subject_code, unit_name, branch, provider)
            for i, m in enumerate(mcqs, 1):
                print(f"Q{i}. {m['question']}")
                for opt in m["options"]:
                    print(" ", opt)
                print("Answer:", m["answer"], "\n")
    else:
        unit_name = units[unit_choice - 1]
        mcqs = generate_mcqs(subject_code, unit_name, branch, provider)
        print(f"\n✅ {len(mcqs)} MCQs for {subject_code} - {unit_name}\n")
        for i, m in enumerate(mcqs, 1):
            print(f"Q{i}. {m['question']}")
            for opt in m["options"]:
                print(" ", opt)
            print("Answer:", m["answer"], "\n")


# -------------------------------
if __name__ == "__main__":
    main()
