import os
import re
import json
import logging
import numpy as np
import faiss
from typing import Dict, List, Union
from PyPDF2 import PdfReader
from dotenv import load_dotenv
from openai import OpenAI

# -------------------------------
# Logging setup
# -------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# -------------------------------
# Environment setup
# -------------------------------
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError(
        "OPENAI_API_KEY not found. Please set it in .env or environment variables.")
client = OpenAI(api_key=OPENAI_API_KEY)

# -------------------------------
# Utility functions
# -------------------------------


def extract_units_from_syllabus(pdf_path: str) -> List[str]:
    reader = PdfReader(pdf_path)
    text = "\n".join([p.extract_text() or "" for p in reader.pages])
    matches = re.findall(r"UNIT\s*\d+\s*[:\-]?\s*(.+)", text, re.IGNORECASE)
    return [m.strip() for m in matches]



def extract_subjects_units_topics_llm(
    syllabus_pdf: str,
    subjects: list[str] = None,
    max_chars: int = 6000,
    skip_first_page: bool = True
) -> dict:
    """
    Extract subjects, units, and topics from a syllabus PDF using GPT-3.5-turbo.
    Always return {course_code: {"subject": subject_name, "units": {unit: topics_text}}}.
    """

    reader = PdfReader(syllabus_pdf)
    pages = list(reader.pages)

    if skip_first_page:
        pages = pages[1:]

    full_text = "\n".join(page.extract_text() or "" for page in pages)

    # Regex for subject headings like "MA101BS: MATRICES AND CALCULUS"
    subject_pattern = re.compile(r"([A-Z]{2,}\d{3}[A-Z]*):\s*([A-Z\s&\-]+)", re.M)
    matches = list(subject_pattern.finditer(full_text))

    sections = {}
    for i, match in enumerate(matches):
        course_code = match.group(1).strip()
        subject_name = match.group(2).strip().title()

        start = match.end()
        end = matches[i+1].start() if i+1 < len(matches) else len(full_text)
        sections[course_code] = {
            "subject": subject_name,
            "text": full_text[start:end].strip()
        }

    combined_units = {}

    for course_code, data in sections.items():
        subject_name = data["subject"]
        subj_text = data["text"]

        if subjects and course_code not in subjects:
            continue

        chunks = [subj_text[i:i+max_chars] for i in range(0, len(subj_text), max_chars)]
        combined_units[course_code] = {"subject": subject_name, "units": {}}

        for chunk in chunks:
            prompt = f"""
You are given the syllabus for subject: {subject_name} (Course Code: {course_code})

{chunk}

Task:
- Extract units and their topics for this subject only.
- Remove "UNIT - I" numbering, keep meaningful titles.
- Return strictly valid JSON in this format:

{{
  "{course_code}": {{
    "subject": "{subject_name}",
    "units": {{
      "Unit title 1": "Topics text...",
      "Unit title 2": "Topics text..."
    }}
  }}
}}
"""

            try:
                response = client.chat.completions.create(
                    model="gpt-3.5-turbo",
                    messages=[
                        {"role": "system", "content": "You are a syllabus parser. Always return valid JSON."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0
                )

                content = response.choices[0].message.content.strip()

                # Handle code fences
                if content.startswith("```"):
                    content = content.strip("`")
                    lines = content.splitlines()
                    if lines and not lines[0].strip().startswith("{"):
                        lines = lines[1:]
                    content = "\n".join(lines)
                    if "```" in content:
                        content = content.rsplit("```", 1)[0]

                parsed = json.loads(content)

                if course_code in parsed and "units" in parsed[course_code]:
                    combined_units[course_code]["units"].update(parsed[course_code]["units"])

            except Exception as e:
                logger.error(f"❌ Error processing {course_code}: {e}")
                logger.error(content)

    return combined_units


def normalize_name(name: str) -> str:
    """Helper: normalize strings for loose matching."""
    return re.sub(r'[^a-z0-9]', '', name.lower())

def canonical_subject_tokens(text: str) -> List[str]:
    """Canonicalize a subject name or text into informative tokens.
    - lowercases
    - keeps only alphabetic tokens
    - drops very short tokens (len < 3)
    - drops common stopwords
    """
    stop = {"and", "the", "for", "with", "into", "from", "to", "of", "in", "on", "by", "an", "as", "at"}
    tokens = re.findall(r"[a-zA-Z]+", text.lower())
    return [t for t in tokens if len(t) >= 3 and t not in stop]


import os
import re
import json
import logging
from typing import Dict, List
from PyPDF2 import PdfReader

logger = logging.getLogger(__name__)

def extract_preserve_math(pdf_path: str) -> str:
    """Extract text from PDF while preserving matrix and math formatting."""
    try:
        reader = PdfReader(pdf_path)
        raw_text = "\n".join([p.extract_text() or "" for p in reader.pages])
    except Exception as e:
        logger.warning(f"Failed to extract from {pdf_path}: {e}")
        return ""

    lines = [l for l in raw_text.splitlines() if l.strip()]
    output_lines = []
    matrix_buf = []

    for line in lines:
        # Detect matrix-like row (mostly numbers separated by spaces)
        if re.match(r"^(\d+[\s,]+){2,}\d+", line.strip()):
            matrix_buf.append(line.strip())
            continue

        # When a matrix block ends, convert to LaTeX
        if matrix_buf:
            latex_matrix = "\\begin{bmatrix}\n" + \
                " \\\\\n".join([" & ".join(row.split()) for row in matrix_buf]) + \
                "\n\\end{bmatrix}"
            output_lines.append(f"Matrix: {latex_matrix}")
            matrix_buf = []

        # Wrap math expressions into LaTeX inline form
        line = re.sub(
            r'(\d+[\+\-\*/=xXyY^]+\d+|∫[^=]+dx|d/dx|√\d+)',
            lambda m: f"${m.group(1)}$",
            line
        )
        output_lines.append(line)

    # Handle last matrix block
    if matrix_buf:
        latex_matrix = "\\begin{bmatrix}\n" + \
            " \\\\\n".join([" & ".join(row.split()) for row in matrix_buf]) + \
            "\n\\end{bmatrix}"
        output_lines.append(f"Matrix: {latex_matrix}")

    return "\n".join(output_lines)



# def extract_preserve_math(pdf_path: str) -> str:
#     """
#     Extract text from PDF while preserving mathematical structure (matrices, equations, integrals)
#     and cleaning up OCR or encoding noise from scanned university question papers.
#     """
#     try:
#         reader = PdfReader(pdf_path)
#         raw_text = "\n".join([p.extract_text() or "" for p in reader.pages])
#     except Exception as e:
#         logger.warning(f"Failed to extract from {pdf_path}: {e}")
#         return ""

#     # --- Step 1: Clean common OCR/unicode artifacts ---
#     replacements = {
#         "": "-", "": "+", "": "x", "": "", "": "", "": "",
#         "": "", "": "", "": "", "": "=", "": "<", "": ">",
#         "": "(", "": ")", "": "∫", "": "∞", "": "π",
#         "": "θ", "": "*", "": "α", "": "β", "": "γ",
#         "": "δ", "": "λ", "": "μ", "": "σ", "": "ω",
#         "": "for all", "": "there exists", "": ")", "": "(",
#         "": " ", "": "∀", "": "∃", "": ",", "": "/",
#         "": "&", "": "0", "": "1", "": "2", "": "3",
#         "": "4", "": "5", "": "6", "": "7", "": "8", "": "9"
#     }
#     for bad, good in replacements.items():
#         raw_text = raw_text.replace(bad, good)

#     # Remove stray invisible characters
#     raw_text = re.sub(r"[\x00-\x1F\x7F-\x9F\u200B-\u200F\u202A-\u202E\uFEFF]", "", raw_text)

#     lines = [l.strip() for l in raw_text.splitlines() if l.strip()]
#     output_lines = []
#     matrix_buf = []

#     for line in lines:
#         # --- Step 2: Detect matrix-like rows ---
#         if re.match(r"^(\d+[\s,]+){2,}\d+", line.strip()):
#             matrix_buf.append(line.strip())
#             continue

#         # --- Step 3: If matrix block ended, convert to LaTeX ---
#         if matrix_buf:
#             latex_matrix = "\\begin{bmatrix}\n" + \
#                 " \\\\\n".join([" & ".join(row.split()) for row in matrix_buf]) + \
#                 "\n\\end{bmatrix}"
#             output_lines.append(f"Matrix: {latex_matrix}")
#             matrix_buf = []

#         # --- Step 4: Wrap inline math (equations, integrals, derivatives) ---
#         line = re.sub(
#             r'(\d+[\+\-\*/=xXyY^]+\d+|∫[^=]+dx|∫[^=]+dy|∫[^=]+dz|d/dx|√\d+)',
#             lambda m: f"${m.group(1)}$",
#             line
#         )
#         output_lines.append(line)

#     # Handle last matrix block
#     if matrix_buf:
#         latex_matrix = "\\begin{bmatrix}\n" + \
#             " \\\\\n".join([" & ".join(row.split()) for row in matrix_buf]) + \
#             "\n\\end{bmatrix}"
#         output_lines.append(f"Matrix: {latex_matrix}")

#     # --- Step 5: Cleanup extra spaces and repeated newlines ---
#     final_text = "\n".join(output_lines)
#     final_text = re.sub(r"\n{3,}", "\n\n", final_text)
#     final_text = re.sub(r"\s{2,}", " ", final_text)

#     return final_text.strip()


# def segregate_questions(questions_dir: str, subjects_units: Dict[str, Dict]) -> Dict[str, Dict[str, List[str]]]:
#     """Enhanced version: classify and preserve LaTeX/matrix formatting."""
#     result: Dict[str, Dict[str, List[str]]] = {}
#     if not os.path.exists(questions_dir):
#         return result

#     # Initialize structure
#     for code, data in subjects_units.items():
#         units = data.get("units", {})
#         result[code] = {unit: [] for unit in units.keys()}
#         result[code].setdefault("unit_unknown", [])

#     # Helper map for subject detection
#     subjname_to_code = {}
#     for code, data in subjects_units.items():
#         subj = data.get("subject", "")
#         canon = re.sub(r"[^a-z0-9]", "", subj.lower())
#         if canon:
#             subjname_to_code[canon] = code

#     for fname in os.listdir(questions_dir):
#         if not fname.lower().endswith(".pdf"):
#             continue

#         #pdf_path = os.path.join(questions_dir, fname)
#         lower_fname = fname.lower()
#         norm_fname = normalize_name(lower_fname)
#         course_code = None

#         for code in subjects_units.keys():
#             if normalize_name(code) in norm_fname:
#                 course_code = code
#                 break

#         # --- Match course code or subject name from filename ---
#         # norm_fname = re.sub(r"[^a-z0-9]", "", fname.lower())
#         # for code in subjects_units.keys():
#         #     if code.lower() in norm_fname:
#         #         course_code = code
#         #         break
#         if not course_code:
#             fname_canon = "".join(canonical_subject_tokens(lower_fname))
#             for norm_subj, code in subjname_to_code.items():
#                 if norm_subj and norm_subj in fname_canon:
#                     course_code = code
#                     break
#         # if not course_code:
#         #     for canon_subj, code in subjname_to_code.items():
#         #         if canon_subj in norm_fname:
#         #             course_code = code
#         #             break

#         # --- If still not matched, read content for detection ---
#         pdf_path = os.path.join(questions_dir, fname)

#         if not course_code:
#             try:
#                 reader_detect = PdfReader(pdf_path)
#                 content_text = "\n".join([p.extract_text() or "" for p in reader_detect.pages])
#                 content_tokens = set(canonical_subject_tokens(content_text))
#                 # prefer subject-name match using token subset/overlap
#                 for norm_subj, code in subjname_to_code.items():
#                     subj_tokens = set(re.findall(r"[a-z]+", norm_subj))
#                     if subj_tokens and len(subj_tokens & content_tokens) >= max(2, len(subj_tokens) - 1):
#                         course_code = code
#                         break
#                 # as fallback, match by raw code string appearance
#                 if not course_code:
#                     for code in subjects_units.keys():
#                         if code in content_text:
#                             course_code = code
#                             break
#                 # final fallback: best token-overlap against subject names
#                 if not course_code and content_tokens:
#                     best_code = None
#                     best_overlap = 0
#                     for code, data in subjects_units.items():
#                         subj = data.get("subject", "")
#                         subj_tokens = set(canonical_subject_tokens(subj))
#                         overlap = len(content_tokens & subj_tokens)
#                         if overlap > best_overlap:
#                             best_overlap = overlap
#                             best_code = code
#                     # require minimal overlap of 2 tokens to avoid random picks
#                     if best_code and best_overlap >= 2:
#                         course_code = best_code
#             except Exception as e:
#                 logger.warning(f"Failed reading {fname} for content-based code detection: {e}")

#         # if not course_code:
#         #     try:
#         #         reader_detect = PdfReader(pdf_path)
#         #         text_content = "\n".join([p.extract_text() or "" for p in reader_detect.pages]).lower()
#         #         for code in subjects_units.keys():
#         #             if code.lower() in text_content:
#         #                 course_code = code
#         #                 break
#         #     except Exception as e:
#         #         logger.warning(f"Could not detect subject in {fname}: {e}")
#         #         continue

#         if not course_code:
#             logger.warning(f"Skipping {fname} (no subject match)")
#             continue

#         subj_name = subjects_units[course_code]["subject"]
#         units_raw = subjects_units[course_code]["units"]

#         # Prepare topics list for classification
#         units_info: Dict[str, List[str]] = {}
#         for unit_name, topics in units_raw.items():
#             if isinstance(topics, list):
#                 unit_topics = [str(t).strip() for t in topics if str(t).strip()]
#             else:
#                 parts = re.split(r"[\n\r\-•;:,]+", str(topics))
#                 unit_topics = [p.strip() for p in parts if p.strip()]
#             units_info[unit_name] = unit_topics[:15]

#         # --- Extract and preserve math ---
#         formatted_text = extract_preserve_math(pdf_path)

#         # --- Split questions layout-aware ---
#         question_blocks = re.split(r"(?m)(?:\n\s*\d+\.\s+|Q\s*\d+\)|(?<=\?)\s*\n)", formatted_text)
#         questions = [q.strip() for q in question_blocks if len(q.strip()) > 15]

#         logger.info(f"📄 {fname} → {course_code} ({subj_name}) | {len(questions)} questions")

#         # --- Classify each question with LLM ---
#         for q in questions:
#             try:
#                 prompt = f"""
# You are a subject expert. Classify the exam question into the correct unit of the subject "{subj_name}" (Course Code: {course_code}).

# The question contains math, matrix, or equation formatting. Preserve LaTeX as is.

# Question:
# {q}

# Units (JSON):
# {json.dumps(units_info, indent=2)}

# Rules:
# - Match based on meaning, even if LaTeX symbols appear.
# - Return strict JSON only.
# """

#                 # Replace with your LLM API call
#                 response = client.chat.completions.create(
#                     model="gpt-4-turbo",
#                     messages=[
#                         {"role": "system", "content": "You are a strict JSON classifier. Preserve LaTeX formatting."},
#                         {"role": "user", "content": prompt}
#                     ],
#                     temperature=0
#                 )
#                 content = response.choices[0].message.content or "{}"
#                 try:
#                     parsed = json.loads(content)
#                 except Exception:
#                     if "{" in content and "}" in content:
#                         snippet = content[content.find("{"):content.rfind("}") + 1]
#                         parsed = json.loads(snippet)
#                     else:
#                         parsed = {}
#                 unit = parsed.get("unit", "unit_unknown")
#                 result[course_code].setdefault(unit, []).append(q)

#             except Exception as e:
#                 logger.error(f"Error classifying {fname}: {e}")
#                 result[course_code]["unit_unknown"].append(q)

#     return result


def segregate_questions(questions_dir: str, subjects_units: Dict[str, Dict]) -> Dict[str, Dict[str, List[str]]]:
    """Use LLM to classify questions into units per subject code.
    Supports matching by course code OR subject name.
    """

    result: Dict[str, Dict[str, List[str]]] = {}
    if not os.path.exists(questions_dir):
        return result

    # Initialize structure
    for code, data in subjects_units.items():
        units = data.get("units", {})
        result[code] = {unit: [] for unit in units.keys()}
        result[code].setdefault("unit_unknown", [])

    # Build helper map: canonical subject tokens joined -> course code
    subjname_to_code: Dict[str, str] = {}
    for code, data in subjects_units.items():
        subj = data.get("subject", "")
        if subj:
            canon = "".join(canonical_subject_tokens(subj))
            if canon:
                subjname_to_code[canon] = code

    for fname in os.listdir(questions_dir):
        if not fname.lower().endswith(".pdf"):
            continue

        lower_fname = fname.lower()
        norm_fname = normalize_name(lower_fname)
        course_code = None

        # 1️⃣ Try match by course code in filename
        for code in subjects_units.keys():
            if normalize_name(code) in norm_fname:
                course_code = code
                break

        # 2️⃣ If no match, try subject name in filename (canonicalized)
        if not course_code:
            fname_canon = "".join(canonical_subject_tokens(lower_fname))
            for norm_subj, code in subjname_to_code.items():
                if norm_subj and norm_subj in fname_canon:
                    course_code = code
                    break

        # 3️⃣ If still no match, detect by scanning PDF text for subject name first, else code
        pdf_path = os.path.join(questions_dir, fname)
        if not course_code:
            try:
                reader_detect = PdfReader(pdf_path)
                content_text = "\n".join([p.extract_text() or "" for p in reader_detect.pages])
                content_tokens = set(canonical_subject_tokens(content_text))
                # prefer subject-name match using token subset/overlap
                for norm_subj, code in subjname_to_code.items():
                    subj_tokens = set(re.findall(r"[a-z]+", norm_subj))
                    if subj_tokens and len(subj_tokens & content_tokens) >= max(2, len(subj_tokens) - 1):
                        course_code = code
                        break
                # as fallback, match by raw code string appearance
                if not course_code:
                    for code in subjects_units.keys():
                        if code in content_text:
                            course_code = code
                            break
                # final fallback: best token-overlap against subject names
                if not course_code and content_tokens:
                    best_code = None
                    best_overlap = 0
                    for code, data in subjects_units.items():
                        subj = data.get("subject", "")
                        subj_tokens = set(canonical_subject_tokens(subj))
                        overlap = len(content_tokens & subj_tokens)
                        if overlap > best_overlap:
                            best_overlap = overlap
                            best_code = code
                    # require minimal overlap of 2 tokens to avoid random picks
                    if best_code and best_overlap >= 2:
                        course_code = best_code
            except Exception as e:
                logger.warning(f"Failed reading {fname} for content-based code detection: {e}")

        if not course_code:
            logger.warning(f"Skipping {fname} (no course code/subject match)")
            continue

        subj_name = subjects_units[course_code]["subject"]
        units_raw = subjects_units[course_code]["units"]

        # Sanitize units to ensure lists of short topic strings
        units_info: Dict[str, List[str]] = {}
        for unit_name, topics in units_raw.items():
            if isinstance(topics, list):
                topic_list = [str(t).strip() for t in topics if str(t).strip()]
            else:
                text = str(topics)
                parts = re.split(r"[\n\r\-•\u2022;:]+", text)
                topic_list = [p.strip() for p in parts if p and len(p.strip()) > 0]
            units_info[unit_name] = [t[:160] for t in topic_list][:15]

        pdf_path = os.path.join(questions_dir, fname)

        # reader = PdfReader(pdf_path)
        # text = "\n".join([p.extract_text() or "" for p in reader.pages])

        formatted_text = extract_preserve_math(pdf_path)
        text = formatted_text

        # Robust question splitting: handle ?, full-width ?, numbering (Qn), 1., (a)
        parts = re.split(r"(?m)(\?|\uFF1F|\n\s*Q\s*\d+\)|\n\s*\d+\.|\n\s*\([a-zA-Z]\))", text)
        segments: List[str] = []
        buf = ""
        for chunk in parts:
            if chunk is None:
                continue
            buf += chunk
            if chunk == "?" or chunk == "\uFF1F" or re.match(r"(?m)^(\s*Q\s*\d+\)|\s*\d+\.|\s*\([a-zA-Z]\))$", (chunk or "").strip()):
                if len(buf.strip()) > 10:
                    segments.append(buf.strip())
                buf = ""
        if len(buf.strip()) > 10:
            segments.append(buf.strip())
        raw_questions = [s if s.endswith("?") else s + "?" for s in segments]
        logger.info(f"📄 {fname} → {course_code} ({subj_name}) | {len(raw_questions)} questions")

        for q in raw_questions:
            try:
                prompt = f"""
You are a subject expert. Classify the exam question into the correct unit of the subject "{subj_name}" (Course Code: {course_code}).

The question contains math, matrix, or equation formatting. Preserve LaTeX as is.

Question:
"{q}"

Units (JSON):
{json.dumps(units_info, indent=2)}

Rules:
- Match by unit titles and topics.
- Always pick the most appropriate unit.
- If irrelevant, return "unit_unknown".
- Match based on meaning, even if LaTeX symbols appear.

Return strictly valid JSON: {{"unit": "unit_name"}}
"""

                response = client.chat.completions.create(
                    model="gpt-3.5-turbo",
                    messages=[
                        {"role": "system", "content": "You are a strict JSON classifier."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0
                )

                classification = response.choices[0].message.content or ""
                # Safer parsing: extract first JSON object if extra text is present
                try:
                    parsed = json.loads(classification)
                except Exception:
                    if "{" in classification and "}" in classification:
                        snippet = classification[classification.find("{"): classification.rfind("}") + 1]
                        try:
                            parsed = json.loads(snippet)
                        except Exception:
                            parsed = {}
                    else:
                        parsed = {}
                unit = parsed.get("unit", "unit_unknown")

                if unit in result[course_code]:
                    result[course_code][unit].append(q)
                else:
                    result[course_code]["unit_unknown"].append(q)

            except Exception as e:
                logger.error(f"Error classifying question for {course_code}: {e}")
                result[course_code]["unit_unknown"].append(q)

    return result

def prepare_unit_chunks(subject_unit_questions: Dict[str, Dict[str, List[str]]], as_list: bool = False):
    unit_chunks = {}
    for subj, units in subject_unit_questions.items():
        unit_chunks[subj] = {}
        for unit, qs in units.items():
            if as_list:
                unit_chunks[subj][unit] = qs
            else:
                unit_chunks[subj][unit] = "\n".join(qs)
    return unit_chunks


def get_embeddings_batch(texts: List[str]) -> List[np.ndarray]:
    resp = client.embeddings.create(
        model="text-embedding-3-small", input=texts)
    return [np.array(d.embedding, dtype=np.float32) for d in resp.data]


def build_faiss_index(subject_unit_chunks: Dict[str, Dict[str, Union[str, List[str]]]], out_index: str, out_meta: str):
    embeddings = []
    metadata = []

    for subj, units in subject_unit_chunks.items():
        for unit, chunk in units.items():
            if isinstance(chunk, list):
                chunk = "\n".join(chunk)
            if not chunk.strip():
                continue
            vec = get_embeddings_batch([chunk])[0]
            embeddings.append(vec)
            metadata.append({"subject": subj, "unit": unit, "chunk": chunk})

    if not embeddings:
        logger.warning("No embeddings generated, skipping FAISS index build.")
        return

    emb_array = np.vstack(embeddings).astype("float32")
    norms = np.linalg.norm(emb_array, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    emb_array /= norms

    index = faiss.IndexFlatIP(emb_array.shape[1])
    index.add(emb_array)

    faiss.write_index(index, out_index)
    with open(out_meta, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    logger.info(f"Saved FAISS index to {out_index}")
    logger.info(f"Saved metadata to {out_meta}")


# -------------------------------
# Branch configuration
# -------------------------------
BRANCHES = {
    "CE": {
        "syllabus_pdf": r"G:\.shortcut-targets-by-id\1y37HXSWykYsR_dvcAiS9598g9Fh13KTa\MCQ-Gen-AI\Syllabus\R22B.Tech.CE(SoftwareEngineering)_IYearSyllabus.pdf",
        "questions_dir": r"G:\.shortcut-targets-by-id\1y37HXSWykYsR_dvcAiS9598g9Fh13KTa\MCQ-Gen-AI\CE\Data"
    },
    "CSE": {
        "syllabus_pdf": r"G:\.shortcut-targets-by-id\1y37HXSWykYsR_dvcAiS9598g9Fh13KTa\MCQ-Gen-AI\Syllabus\R22B.Tech.CSECourseStructureSyllabus2.pdf",
        "questions_dir": r"G:\.shortcut-targets-by-id\1y37HXSWykYsR_dvcAiS9598g9Fh13KTa\MCQ-Gen-AI\CSE\Data"
    }
}

# -------------------------------
# Run pipeline per branch
# -------------------------------


def run_pipeline(branch: str, config: dict):
    syllabus_pdf = config["syllabus_pdf"]
    questions_dir = config["questions_dir"]

    logger.info("=" * 60)
    logger.info(f"Running pipeline for branch: {branch}")
    logger.info("=" * 60)

    branch_data_folder = os.path.join("data", branch)
    os.makedirs(branch_data_folder, exist_ok=True)

    # Step 1: Extract units
    if syllabus_pdf and os.path.exists(syllabus_pdf):
        subjects_units = extract_subjects_units_topics_llm(
            syllabus_pdf, skip_first_page=True)
        # Retry without skipping first page if empty
        if not subjects_units:
            logger.warning(f"No units extracted for {branch} with skip_first_page=True. Retrying with skip_first_page=False.")
            subjects_units = extract_subjects_units_topics_llm(
                syllabus_pdf, skip_first_page=False)
        out_file = os.path.join(
            branch_data_folder, f"subjects_units_{branch}.json")
        if subjects_units:
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(subjects_units, f, indent=2, ensure_ascii=False)
            logger.info(f"Wrote subjects/units to {out_file} (subjects={len(subjects_units)})")
        else:
            logger.warning(f"subjects_units is empty for {branch}; not writing {out_file}.")
    else:
        subjects_units = {}
        logger.warning(f"No syllabus PDF for {branch}")

    # Step 2: Segregate questions
    if questions_dir and os.path.exists(questions_dir):
        segregated = segregate_questions(questions_dir, subjects_units)
        out_file = os.path.join(
            branch_data_folder, f"segregated_questions_{branch}.json")
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(segregated, f, indent=2, ensure_ascii=False)
    else:
        segregated = {}
        logger.warning(f"No questions dir for {branch}")

    # Step 3: Prepare unit chunks
    if segregated:
        unit_chunks = prepare_unit_chunks(segregated)
        # Step 4: Build FAISS
        out_index = os.path.join(
            branch_data_folder, f"faiss_index_{branch}.idx")
        out_meta = os.path.join(
            branch_data_folder, f"faiss_metadata_{branch}.json")
        build_faiss_index(unit_chunks, out_index, out_meta)
    else:
        logger.warning(f"Skipping FAISS for {branch}, no questions found.")


# -------------------------------
# Run all branches sequentially
# -------------------------------
if __name__ == "__main__":
    for branch, config in BRANCHES.items():
        run_pipeline(branch, config)
