import os
import re
import json
import logging
import numpy as np
import fitz  # PyMuPDF
import faiss
from typing import Dict, List, Union
from PyPDF2 import PdfReader
from dotenv import load_dotenv
from openai import OpenAI

# ----------------------------- #
# CONFIGURATION
# ----------------------------- #
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError(
        "OPENAI_API_KEY not found. Please set it in .env or environment variables.")

client = OpenAI(api_key=OPENAI_API_KEY)

# File paths
QUESTION_PAPER_PATH = r"D:\Helloworld\merged_MetCal.pdf"
SYLLABUS_PDF_PATH = r"G:\.shortcut-targets-by-id\1y37HXSWykYsR_dvcAiS9598g9Fh13KTa\MCQ-Gen-AI\Syllabus\R22B.Tech.CE(SoftwareEngineering)_IYearSyllabus.pdf"
OUTPUT_DIR = "math_processed_data"
OUTPUT_FILE = "cleaned_questions_integrated.txt"
DEBUG_FILE = "extracted_text_debug_integrated.txt"

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Logging setup
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ----------------------------- #
# STEP 1: PDF TEXT EXTRACTION ()
# ----------------------------- #


def extract_text_with_layout(pdf_path):
    """Extract text from PDF while preserving layout information."""
    try:
        doc = fitz.open(pdf_path)
        logger.info(f"PDF opened successfully. Total pages: {len(doc)}")

        text_pages = []
        for i, page in enumerate(doc):
            page_text = page.get_text("text")
            text_pages.append(f"\n\n--- PAGE {i+1} ---\n\n{page_text}")
            logger.info(
                f"Extracted {len(page_text)} characters from page {i+1}")

        # Check if we extracted reasonable content
        if not any(len(page.strip()) > 100 for page in text_pages):
            logger.warning(
                "⚠️ WARNING: No pages with substantial text content were found!")
            logger.warning(
                "This PDF may be image-based or need OCR processing.")

        doc.close()
        return "\n".join(text_pages)
    except Exception as e:
        logger.error(f"❌ Error extracting text from PDF: {e}")
        return f"Error extracting text: {e}"


def clean_text(raw_text):
    """Clean watermarks, headers, and other noise from extracted text."""
    original_length = len(raw_text)

    patterns = [
        r"JNTUH.*?(Used|USED|USED PAPERS).*?\d{4}",
        r"Code No:\s*\d+\s*",
        r"R\d{2}",  # e.g. R22
        r"JAWAHARLAL NEHRU TECHNOLOGICAL UNIVERSITY.*?\n",
        r"---*ooOoo---*",
        r"Page\s*\d+",  # page numbering
    ]

    # Apply the patterns one by one
    for pat in patterns:
        before_length = len(raw_text)
        raw_text = re.sub(pat, "", raw_text, flags=re.IGNORECASE | re.DOTALL)
        after_length = len(raw_text)
        chars_removed = before_length - after_length
        if chars_removed > 0:
            logger.info(
                f"Removed {chars_removed} characters using pattern: {pat}")

    # Normalize whitespace but preserve paragraph breaks
    raw_text = re.sub(r'\n{3,}', '\n\n', raw_text.strip())

    final_length = len(raw_text)
    logger.info(
        f"Text length before cleaning: {original_length}, after cleaning: {final_length}")
    return raw_text


def extract_questions_with_llm(clean_text):
    """Use OpenAI LLM to extract questions from cleaned text."""
    prompt = f"""
You are an expert in processing academic examination papers.
Your task is to identify and extract the questions from the exam paper text.

IMPORTANT: This is a math/engineering exam with complex notation. Extract ALL questions, both MCQ and non-MCQ types.

Instructions:
1. Preserve the original structure (PART-A, PART-B sections)
2. Keep question numbering intact (1.a, 1.b, etc.)
3. Include mark allocations [5+5], [10], etc.
4. Maintain all mathematical expressions exactly as written
5. Preserve any formulas, equations, matrices or special notation
6. Keep "OR" divisions between alternative questions
7. Format the output in clean plain text with proper spacing

Reformat the text for readability but DO NOT change any of the actual content.
Do not invent or add questions that aren't present in the original.

Here is the exam paper text:
{clean_text}
"""

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )

    return response.choices[0].message.content.strip()

# ----------------------------- #
# STEP 2: SYLLABUS PROCESSING ()
# ----------------------------- #


def extract_subjects_units_topics_llm(syllabus_pdf, max_chars=6000, skip_first_page=True):
    """Extract subjects, units, and topics from syllabus PDF using LLM."""
    reader = PdfReader(syllabus_pdf)
    pages = list(reader.pages)

    if skip_first_page:
        pages = pages[1:]

    full_text = "\n".join(page.extract_text() or "" for page in pages)

    # Regex for subject headings like "MA101BS: MATRICES AND CALCULUS"
    subject_pattern = re.compile(
        r"([A-Z]{2,}\d{3}[A-Z]*):\s*([A-Z\s&\-]+)", re.M)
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

        chunks = [subj_text[i:i+max_chars]
                  for i in range(0, len(subj_text), max_chars)]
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
                        {"role": "system",
                            "content": "You are a syllabus parser. Always return valid JSON."},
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
                    combined_units[course_code]["units"].update(
                        parsed[course_code]["units"])

            except Exception as e:
                logger.error(f"❌ Error processing {course_code}: {e}")
                logger.error(f"Content: {content}")

    return combined_units


def normalize_name(name: str) -> str:
    """Normalize strings for loose matching."""
    return re.sub(r'[^a-z0-9]', '', name.lower())


def canonical_subject_tokens(text: str) -> List[str]:
    """Canonicalize a subject name or text into informative tokens."""
    stop = {"and", "the", "for", "with", "into", "from",
            "to", "of", "in", "on", "by", "an", "as", "at"}
    tokens = re.findall(r"[a-zA-Z]+", text.lower())
    return [t for t in tokens if len(t) >= 3 and t not in stop]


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

# ----------------------------- #
# STEP 3: QUESTION SEGREGATION AND CHUNKING
# ----------------------------- #


def segregate_questions_by_subject(questions_text: str, subjects_units: Dict[str, Dict]) -> Dict[str, Dict[str, List[str]]]:
    """Segregate questions by subject and unit using LLM classification."""
    result: Dict[str, Dict[str, List[str]]] = {}

    # Initialize structure
    for code, data in subjects_units.items():
        units = data.get("units", {})
        result[code] = {unit: [] for unit in units.keys()}
        result[code].setdefault("unit_unknown", [])

    # Split questions from the extracted text
    question_blocks = re.split(
        r"(?m)(?:\n\s*\d+\.\s+|Q\s*\d+\)|(?<=\?)\s*\n)", questions_text)
    questions = [q.strip() for q in question_blocks if len(q.strip()) > 15]

    logger.info(f"Found {len(questions)} questions to classify")

    for question in questions:
        # Try to classify question by subject first
        classified = False

        for course_code, data in subjects_units.items():
            subject_name = data["subject"]
            units_info = data["units"]

            # Prepare topics list for classification
            units_info_formatted: Dict[str, List[str]] = {}
            for unit_name, topics in units_info.items():
                if isinstance(topics, list):
                    unit_topics = [str(t).strip()
                                   for t in topics if str(t).strip()]
                else:
                    parts = re.split(r"[\n\r\-•;:,]+", str(topics))
                    unit_topics = [p.strip() for p in parts if p.strip()]
                units_info_formatted[unit_name] = unit_topics[:15]

            try:
                prompt = f"""
You are a subject expert. Classify the exam question into the correct unit of the subject "{subject_name}" (Course Code: {course_code}).

Question:
{question}

Units (JSON):
{json.dumps(units_info_formatted, indent=2)}

Rules:
- Match by unit titles and topics.
- Always pick the most appropriate unit.
- If irrelevant, return "unit_unknown".
- Match based on meaning, even if mathematical symbols appear.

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

                # Parse JSON response
                try:
                    parsed = json.loads(classification)
                except Exception:
                    if "{" in classification and "}" in classification:
                        snippet = classification[classification.find(
                            "{"): classification.rfind("}") + 1]
                        try:
                            parsed = json.loads(snippet)
                        except Exception:
                            parsed = {}
                    else:
                        parsed = {}

                unit = parsed.get("unit", "unit_unknown")

                if unit in result[course_code]:
                    result[course_code][unit].append(question)
                    classified = True
                    logger.info(
                        f"Classified question to {course_code} -> {unit}")
                    break

            except Exception as e:
                logger.error(
                    f"Error classifying question for {course_code}: {e}")
                continue

        # If not classified to any subject, add to unknown for all subjects
        if not classified:
            for course_code in result.keys():
                result[course_code]["unit_unknown"].append(question)

    return result


def prepare_chunks_for_embedding(segregated_questions: Dict[str, Dict[str, List[str]]]) -> Dict[str, Dict[str, Union[str, List[str]]]]:
    """Prepare chunks for embedding - both individual questions and unit aggregates."""
    chunks_data = {
        "individual_questions": {},
        "unit_aggregates": {},
        "subject_aggregates": {}
    }

    # Individual questions (for fine-grained search)
    individual_chunks = {}
    for course_code, units in segregated_questions.items():
        individual_chunks[course_code] = {}
        for unit, questions in units.items():
            individual_chunks[course_code][unit] = questions

    # Unit aggregates (for unit-level search)
    unit_aggregates = {}
    for course_code, units in segregated_questions.items():
        unit_aggregates[course_code] = {}
        for unit, questions in units.items():
            if questions:  # Only create aggregate if there are questions
                unit_aggregates[course_code][unit] = "\n".join(questions)

    # Subject aggregates (for subject-level search)
    subject_aggregates = {}
    for course_code, units in segregated_questions.items():
        all_questions = []
        for unit_questions in units.values():
            all_questions.extend(unit_questions)
        if all_questions:
            subject_aggregates[course_code] = "\n".join(all_questions)

    chunks_data["individual_questions"] = individual_chunks
    chunks_data["unit_aggregates"] = unit_aggregates
    chunks_data["subject_aggregates"] = subject_aggregates

    return chunks_data

# ----------------------------- #
# STEP 4: EMBEDDING AND FAISS INDEX
# ----------------------------- #


def get_embeddings_batch(texts: List[str]) -> List[np.ndarray]:
    """Get embeddings for a batch of texts."""
    resp = client.embeddings.create(
        model="text-embedding-3-small", input=texts)
    return [np.array(d.embedding, dtype=np.float32) for d in resp.data]


def build_faiss_index(chunks_data: Dict, out_index: str, out_meta: str):
    """Build FAISS index from chunks data."""
    embeddings = []
    metadata = []

    # Index unit aggregates
    for subj, units in chunks_data["unit_aggregates"].items():
        for unit, chunk in units.items():
            if not chunk.strip():
                continue
            vec = get_embeddings_batch([chunk])[0]
            embeddings.append(vec)
            metadata.append({
                "type": "unit_aggregate",
                "subject": subj,
                "unit": unit,
                "chunk": chunk,
                "question_count": len(chunks_data["individual_questions"][subj][unit]) if subj in chunks_data["individual_questions"] and unit in chunks_data["individual_questions"][subj] else 0
            })

    # Index subject aggregates
    for subj, chunk in chunks_data["subject_aggregates"].items():
        if not chunk.strip():
            continue
        vec = get_embeddings_batch([chunk])[0]
        embeddings.append(vec)
        metadata.append({
            "type": "subject_aggregate",
            "subject": subj,
            "unit": "all",
            "chunk": chunk,
            "question_count": sum(len(questions) for questions in chunks_data["individual_questions"][subj].values()) if subj in chunks_data["individual_questions"] else 0
        })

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

# ----------------------------- #
# MAIN EXECUTION
# ----------------------------- #


def main():
    logger.info("🚀 Starting integrated question processing pipeline...")

    # Step 1: Extract and clean questions from question paper
    logger.info("📘 Step 1: Extracting text from question paper...")
    raw_text = extract_text_with_layout(QUESTION_PAPER_PATH)

    # Save raw extracted text for debugging
    with open(os.path.join(OUTPUT_DIR, f"{DEBUG_FILE}.raw"), "w", encoding="utf-8") as f:
        f.write(f"PDF Path: {QUESTION_PAPER_PATH}\n\n")
        f.write(raw_text)
    logger.info(
        f"Raw extracted text saved to {os.path.join(OUTPUT_DIR, f'{DEBUG_FILE}.raw')}")

    logger.info("🧹 Cleaning watermarks and headers...")
    cleaned_text = clean_text(raw_text)

    # Save cleaned text for debugging
    with open(os.path.join(OUTPUT_DIR, DEBUG_FILE), "w", encoding="utf-8") as f:
        f.write(f"PDF Path: {QUESTION_PAPER_PATH}\n\n")
        f.write(cleaned_text)
    logger.info(
        f"Cleaned text saved to {os.path.join(OUTPUT_DIR, DEBUG_FILE)}")

    # Check if there's actual text content
    if len(cleaned_text.strip()) < 50:
        logger.error(
            "❌ Very little text was extracted from the PDF! The PDF might be scanned or image-based.")
        return

    logger.info("🤖 Using LLM to extract questions...")
    questions_only = extract_questions_with_llm(cleaned_text)

    with open(os.path.join(OUTPUT_DIR, OUTPUT_FILE), "w", encoding="utf-8") as f:
        f.write(questions_only)
    logger.info(
        f"✅ Questions extracted and saved to {os.path.join(OUTPUT_DIR, OUTPUT_FILE)}")

    # Step 2: Process syllabus
    logger.info("📚 Step 2: Processing syllabus...")
    subjects_units = extract_subjects_units_topics_llm(
        SYLLABUS_PDF_PATH, skip_first_page=True)

    # Save syllabus structure
    syllabus_file = os.path.join(OUTPUT_DIR, "syllabus_structure.json")
    with open(syllabus_file, "w", encoding="utf-8") as f:
        json.dump(subjects_units, f, indent=2, ensure_ascii=False)
    logger.info(f"✅ Syllabus structure saved to {syllabus_file}")

    # Step 3: Segregate questions by subject and unit
    logger.info("🎯 Step 3: Segregating questions by subject and unit...")
    segregated_questions = segregate_questions_by_subject(
        questions_only, subjects_units)

    # Save segregated questions
    segregated_file = os.path.join(OUTPUT_DIR, "segregated_questions.json")
    with open(segregated_file, "w", encoding="utf-8") as f:
        json.dump(segregated_questions, f, indent=2, ensure_ascii=False)
    logger.info(f"✅ Segregated questions saved to {segregated_file}")

    # Step 4: Prepare chunks for embedding
    logger.info("🔗 Step 4: Preparing chunks for embedding...")
    chunks_data = prepare_chunks_for_embedding(segregated_questions)

    # Save chunks data
    chunks_file = os.path.join(OUTPUT_DIR, "chunks_data.json")
    with open(chunks_file, "w", encoding="utf-8") as f:
        json.dump(chunks_data, f, indent=2, ensure_ascii=False)
    logger.info(f"✅ Chunks data saved to {chunks_file}")

    # Step 5: Build FAISS index
    logger.info("🔍 Step 5: Building FAISS index for similarity search...")
    out_index = os.path.join(OUTPUT_DIR, "faiss_index.idx")
    out_meta = os.path.join(OUTPUT_DIR, "faiss_metadata.json")
    build_faiss_index(chunks_data, out_index, out_meta)

    logger.info("🎉 Pipeline completed successfully!")
    logger.info(f"All output files saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
