import os
import json
import re
import faiss
import numpy as np
# import sympy as sp
from typing import List, Dict
from openai import OpenAI
from google import genai
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configuration
PROCESSED_DATA_DIR = "math_processed_data"
OUTPUT_DIR = "math_mcqs_output"

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load clients
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
google_client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

# Global variable to avoid reloading FAISS index
_FAISS_CACHE = None


def get_faiss_data():
    """Get FAISS data with caching to avoid reloading"""
    global _FAISS_CACHE
    if _FAISS_CACHE is None:
        _FAISS_CACHE = load_math_data()
    return _FAISS_CACHE


def check_faiss_metadata_structure():
    """Diagnostic function to check FAISS metadata structure"""
    try:
        faiss_meta_path = os.path.join(
            PROCESSED_DATA_DIR, "faiss_metadata.json")
        with open(faiss_meta_path, "r", encoding="utf-8") as f:
            faiss_metadata = json.load(f)

        print("🔍 FAISS Metadata Structure Analysis:")
        if isinstance(faiss_metadata, list):
            print(f"Metadata is a list with {len(faiss_metadata)} items")
            if faiss_metadata:
                print("First metadata item keys:",
                      list(faiss_metadata[0].keys()))
        elif isinstance(faiss_metadata, dict):
            print(f"Top-level keys: {list(faiss_metadata.keys())}")
            if "metadata" in faiss_metadata:
                metadata_list = faiss_metadata["metadata"]
                print(f"Metadata list length: {len(metadata_list)}")
                if metadata_list:
                    print("First metadata item keys:",
                          list(metadata_list[0].keys()))
            else:
                print("❌ No 'metadata' key found")
                print("Actual structure:", faiss_metadata)
        else:
            print(f"Metadata is of type {type(faiss_metadata)}")

    except Exception as e:
        print(f"❌ Error checking metadata: {e}")

# Math validation functions


def contains_math_keywords(text: str) -> bool:
    """Check if text contains mathematical keywords - more inclusive"""
    math_keywords = [
        # Calculus
        'integral', 'derivative', 'differentiate', 'integrate', 'calculus',
        'limit', 'function', 'differential', 'continuous', 'differentiable',
        # Algebra
        'matrix', 'determinant', 'eigenvalue', 'vector', 'linear', 'rank',
        'equation', 'solve', 'root', 'polynomial', 'quadratic',
        # General math
        'evaluate', 'find', 'compute', 'calculate', 'determine', 'prove',
        'volume', 'area', 'surface', 'solid', 'rotation', 'curve',
        # Symbols and notation
        'sin(', 'cos(', 'tan(', 'log(', 'ln(', 'exp(', '^', '²', '³',
        'π', 'theta', 'alpha', 'beta', 'gamma', 'sigma'
    ]
    text_lower = text.lower()
    return any(keyword in text_lower for keyword in math_keywords)


def contains_math_symbols(text: str) -> bool:
    """Check if text contains mathematical symbols"""
    math_patterns = [
        r'\d+\.?\d*',  # Numbers
        r'[+\-*/=^]',  # Operators
        r'[∫∑∏∞√]',    # Math symbols
        r'[α-ω]',      # Greek letters
        r'[xyzt]\(',   # Functions like f(x)
        r'\\int',      # LaTeX integral
        r'\\frac',     # LaTeX fraction
        r'\\sum',      # LaTeX sum
        r'\\iint',     # LaTeX double integral
        r'\\iiint',    # LaTeX triple integral
    ]
    import re
    for pattern in math_patterns:
        if re.search(pattern, text):
            return True
    return False


def fix_integral_notation(text: str) -> str:
    """Fix integral notation to display properly"""
    # Handle LaTeX-style integrals and make them display correctly
    fixes = [
        # Replace LaTeX integrals with proper symbols
        (r'\\int', '∫'),
        (r'\\iint', '∬'),
        (r'\\iiint', '∭'),
        (r'\\oint', '∮'),
        # Fix limits formatting
        (r'_\s*{\s*([^}]+)\s*}\s*\^\s*{\s*([^}]+)\s*}', r'_{\1}^{\2}'),
        (r'_\s*(\d+)\s*\^\s*(\d+)', r'_{\1}^{\2}'),
        (r'_\s*(\w+)\s*\^\s*(\w+)', r'_{\1}^{\2}'),
        # Fix fractions
        (r'\\frac\s*{\s*([^}]+)\s*}\s*{\s*([^}]+)\s*}', r'(\1)/(\2)'),
        # Remove unnecessary LaTeX commands
        (r'\\', ''),
        # Ensure proper spacing around integrals
        (r'∫\s*(\w)', r'∫ \1'),
        (r'(\w)\s*∫', r'\1 ∫'),
    ]
    
    for pattern, replacement in fixes:
        text = re.sub(pattern, replacement, text)
    
    return text


def math_validation_filter(mcqs: List[Dict]) -> List[Dict]:
    """Filter and validate MCQs for mathematical correctness - IMPROVED VERSION"""
    validated_mcqs = []

    for mcq in mcqs:
        question = mcq['question']
        
        # Fix integral notation before validation
        question = fix_integral_notation(question)
        mcq['question'] = question
        
        # Also fix options notation
        fixed_options = []
        for option in mcq['options']:
            fixed_option = fix_integral_notation(option)
            fixed_options.append(fixed_option)
        mcq['options'] = fixed_options

        # More lenient validation - accept if either has keywords OR symbols
        has_math_content = contains_math_keywords(
            question) or contains_math_symbols(question)

        if not has_math_content:
            print(
                f"⚠️  Skipping non-mathematical question: {question[:60]}...")
            continue

        # Check if question is reasonably complete
        if len(question.split()) < 4:
            print(f"⚠️  Skipping too short question: {question[:60]}...")
            continue

        # Check options structure
        options = mcq['options']
        if len(options) != 4:
            print(
                f"⚠️  Skipping question with incorrect options count: {len(options)}")
            continue

        validated_mcqs.append(mcq)

    print(
        f"📊 Math validation: {len(mcqs)} input, {len(validated_mcqs)} output")
    return validated_mcqs


def load_math_data():
    """Load the processed math data from math_processor.py output"""
    try:
        # Load syllabus structure
        syllabus_path = os.path.join(
            PROCESSED_DATA_DIR, "syllabus_structure.json")
        with open(syllabus_path, "r", encoding="utf-8") as f:
            syllabus_structure = json.load(f)

        # Load segregated questions
        segregated_path = os.path.join(
            PROCESSED_DATA_DIR, "segregated_questions.json")
        with open(segregated_path, "r", encoding="utf-8") as f:
            segregated_questions = json.load(f)

        # Load FAISS metadata and index for similarity search
        faiss_meta_path = os.path.join(
            PROCESSED_DATA_DIR, "faiss_metadata.json")
        with open(faiss_meta_path, "r", encoding="utf-8") as f:
            faiss_metadata = json.load(f)

        # Try both possible index filenames
        faiss_index_paths = [
            os.path.join(PROCESSED_DATA_DIR, "faiss_index_math.idx"),
            os.path.join(PROCESSED_DATA_DIR, "faiss_index.idx")
        ]

        faiss_index = None
        for index_path in faiss_index_paths:
            if os.path.exists(index_path):
                faiss_index = faiss.read_index(index_path)
                print(f"✅ Loaded FAISS index from: {index_path}")
                break

        if faiss_index is None:
            raise FileNotFoundError(
                f"FAISS index not found. Tried: {faiss_index_paths}")

        return syllabus_structure, segregated_questions, faiss_metadata, faiss_index
    except FileNotFoundError as e:
        raise FileNotFoundError(
            f"Math processed data not found. Please run math_processor.py first. Error: {e}")


def get_embedding(text: str) -> np.ndarray:
    """Get embedding for text using OpenAI"""
    resp = openai_client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    emb = np.array(resp.data[0].embedding, dtype=np.float32)
    return emb / np.linalg.norm(emb)


def similarity_search_math(query: str, top_k: int = 5) -> List[Dict]:
    """Perform similarity search on math questions - IMPROVED VERSION"""
    try:
        _, _, faiss_metadata, faiss_index = get_faiss_data()

        # Handle different metadata structures
        metadata_list = None
        if isinstance(faiss_metadata, list):
            metadata_list = faiss_metadata
            print("📁 Metadata is a direct list")
        elif isinstance(faiss_metadata, dict) and "metadata" in faiss_metadata:
            metadata_list = faiss_metadata["metadata"]
            print("📁 Metadata is under 'metadata' key")
        else:
            print(f"⚠️  Unknown metadata structure: {type(faiss_metadata)}")
            if isinstance(faiss_metadata, dict):
                print(f"Available keys: {list(faiss_metadata.keys())}")
            return []

        if not metadata_list:
            print("⚠️  Empty metadata list")
            return []

        # Get query embedding
        query_embedding = get_embedding(query).reshape(1, -1)

        # Search
        distances, indices = faiss_index.search(query_embedding, top_k)

        # Return relevant chunks
        results = []
        for idx, distance in zip(indices[0], distances[0]):
            if 0 <= idx < len(metadata_list):
                result = metadata_list[idx].copy()
                result["similarity_score"] = float(1 - distance)
                results.append(result)

        print(f"🔍 Similarity search found {len(results)} relevant chunks")
        return results

    except Exception as e:
        print(f"⚠️  Similarity search failed: {e}")
        import traceback
        print(f"Debug: {traceback.format_exc()}")
        return []


def get_unit_questions(subject_code: str, unit_name: str, segregated_questions: Dict) -> List[str]:
    """Get questions for a specific subject and unit"""
    if subject_code not in segregated_questions:
        raise ValueError(
            f"Subject code {subject_code} not found in segregated questions")
    
    subject_data = segregated_questions[subject_code]
    if not isinstance(subject_data, dict):
        raise ValueError(
            f"Data for subject code {subject_code} is not in the expected format")

    if unit_name not in subject_data:
        available_units = list(subject_data.keys())
        raise ValueError(
            f"Unit {unit_name} not found. Available units: {available_units}")
    
    unit_questions = subject_data[unit_name]
    if not isinstance(unit_questions, list):
        return []
        
    return unit_questions


def get_syllabus_context(subject_code: str, unit_name: str, syllabus_structure: Dict) -> str:
    """Get syllabus context for a specific subject and unit"""
    if subject_code not in syllabus_structure:
        raise ValueError(
            f"Subject code {subject_code} not found in syllabus structure")

    subject_data = syllabus_structure[subject_code]
    if not isinstance(subject_data, dict):
        return f"Subject: {subject_code}\nUnit: {unit_name}\nSyllabus Topics: Not available"
    
    subject_name = subject_data.get("subject", subject_code)

    if "units" not in subject_data:
        return f"Subject: {subject_name} ({subject_code})\nUnit: {unit_name}\nSyllabus Topics: Not available"
    
    if not isinstance(subject_data["units"], dict):
        return f"Subject: {subject_name} ({subject_code})\nUnit: {unit_name}\nSyllabus Topics: Not available"
    
    if unit_name not in subject_data["units"]:
        available_units = list(subject_data["units"].keys())
        raise ValueError(
            f"Unit {unit_name} not found in syllabus. Available units: {available_units}")

    syllabus_content = subject_data["units"][unit_name]
    return f"Subject: {subject_name} ({subject_code})\nUnit: {unit_name}\nSyllabus Topics:\n{syllabus_content}"


# def generate_math_mcqs(
#     subject_code: str,
#     unit_name: str,
#     provider: str = "openai",
#     num_mcqs: int = 5,
#     difficulty: str = "medium"
# ) -> List[Dict]:
#     """
#     Generate math MCQs for a given subject code and unit name.
#     provider: 'openai' or 'google'
#     difficulty: 'easy', 'medium', 'hard'
#     """

#     # Load the processed math data - USING CACHE
#     syllabus_structure, segregated_questions, faiss_metadata, faiss_index = get_faiss_data()

#     # Get syllabus context
#     syllabus_context = get_syllabus_context(
#         subject_code, unit_name, syllabus_structure)

#     # Get existing questions for the unit using similarity search
#     search_query = f"{subject_code} {unit_name} mathematics {difficulty}"
#     similar_chunks = similarity_search_math(search_query, top_k=5)

#     # Prepare context from similar questions
#     questions_context = ""
#     if similar_chunks:
#         questions_context = "Most Relevant Previous Questions:\n"
#         for i, chunk in enumerate(similar_chunks[:3]):
#             questions_context += f"{i+1}. {chunk['chunk'][:200]}...\n"
#     else:
#         # Fallback to unit questions if similarity search fails
#         print("⚠️  Using fallback method (unit questions)")
#         unit_questions = get_unit_questions(
#             subject_code, unit_name, segregated_questions)
#         if unit_questions:
#             questions_context = "Existing Questions from Previous Papers:\n"
#             questions_context += "\n".join(
#                 [f"{i+1}. {q}" for i, q in enumerate(unit_questions[:5])])
#         else:
#             questions_context = "No existing questions found for this unit."

#     context = f"""
#     {syllabus_context}
    
#     {questions_context}
#     """

#     prompt = f"""
#     You are an expert math exam question setter specializing in engineering mathematics.
#     Generate {num_mcqs} multiple-choice questions (MCQs) with 4 options each
#     for the following subject unit. The questions should be at {difficulty} difficulty level.
    
#     CRITICAL FOR INTEGRATION QUESTIONS:
#     - Use proper integral symbols: ∫ for single, ∬ for double, ∭ for triple integrals
#     - Format limits correctly: ∫_{lower}^{upper} f(x) dx
#     - For multiple integrals: ∬_{region} f(x,y) dx dy
#     - Preserve all mathematical notation exactly as it should appear
#     - Use proper formatting for fractions, exponents, and special functions
    
#     IMPORTANT FOR ALL MATH QUESTIONS:
#     - Preserve all mathematical notation, formulas, and symbols exactly
#     - Use proper mathematical formatting (subscripts, superscripts, Greek letters, etc.)
#     - Include questions involving matrices, calculus, differential equations, etc. as relevant
#     - Ensure options are mathematically precise
#     - Focus on conceptual understanding and problem-solving
    
#     Each MCQ must include:
#     - "question" (the question text with proper math notation)
#     - "options" (list of 4 choices, all mathematically precise)
#     - "answer" (the correct option letter: A, B, C, or D)
#     - "explanation" (brief explanation of the solution with mathematical reasoning)
    
#     Sample Integration Question Format:
#     Question: "Evaluate the double integral ∬_{0}^{1} ∫_{0}^{2} (x² + y²) dy dx"
#     Options: ["A. 2/3", "B. 4/3", "C. 8/3", "D. 16/3"]
#     Answer: "C"
#     Explanation: "First integrate with respect to y: ∫(x² + y²)dy = x²y + y³/3 from 0 to 2 = 2x² + 8/3. Then integrate with respect to x: ∫(2x² + 8/3)dx = 2x³/3 + 8x/3 from 0 to 1 = 2/3 + 8/3 = 10/3"
    
#     Context:
#     {context}
    
#     Output must be valid JSON list of objects with keys: "question", "options", "answer", "explanation".
#     """

#     if provider == "openai":
#         response = openai_client.chat.completions.create(
#             model="gpt-4",  # Using GPT-4 for better math reasoning
#             messages=[
#                 {"role": "system", "content": "You are a strict math MCQ generator. Return valid JSON without any markdown formatting. Preserve all mathematical notation exactly. Use proper integral symbols and limit formatting."},
#                 {"role": "user", "content": prompt},
#             ],
#             temperature=0.7,
#         )
#         result = response.choices[0].message.content.strip()

#     elif provider == "google":
#         model = google_client.GenerativeModel("gemini-pro")
#         response = model.generate_content(prompt)
#         result = response.text.strip()

#     else:
#         raise ValueError("Provider must be 'openai' or 'google'")

#     # Clean up result in case it contains markdown code fences
#     if result.startswith("```json"):
#         result = result.replace("```json", "", 1)
#     if result.startswith("```"):
#         result = result.replace("```", "", 1)
#     if result.endswith("```"):
#         result = result.rsplit("```", 1)[0]
#     result = result.strip()

#     # Fix backslash escaping issues that might cause JSON parsing errors
#     try:
#         # First try parsing as is
#         mcqs = json.loads(result)
#     except json.JSONDecodeError:
#         # If parsing fails, try fixing common escape issues
#         # This regex handles LaTeX expressions like \( and \) and other math symbols
#         fixed_result = re.sub(r'\\([^"\\/bfnrtu])', r'\\\\\\1', result)
#         try:
#             mcqs = json.loads(fixed_result)
#         except json.JSONDecodeError as e:
#             # If still fails, try a more direct approach by raw-encoding the string
#             try:
#                 # Replace all single backslashes with double backslashes except already escaped ones
#                 safer_result = result.replace('\\', '\\\\').replace('\\\\\\\\', '\\\\')
#                 mcqs = json.loads(safer_result)
#             except json.JSONDecodeError as e:
#                 raise ValueError(f"Invalid JSON output: {result[:200]}... Error: {str(e)}")

#     # Validate structure
#     for mcq in mcqs:
#         if not all(key in mcq for key in ["question", "options", "answer", "explanation"]):
#             raise ValueError("Missing required keys in MCQ structure")
#         if len(mcq["options"]) != 4:
#             raise ValueError("Each MCQ must have exactly 4 options")

#     # Apply math validation filter (which now includes integral notation fixing)
#     validated_mcqs = math_validation_filter(mcqs)

#     print(
#         f"✅ Generated {len(mcqs)} MCQs, {len(validated_mcqs)} passed math validation")

#     return validated_mcqs
def generate_math_mcqs(
    subject_code: str,
    unit_name: str,
    provider: str = "openai",
    num_mcqs: int = 5,
    difficulty: str = "medium"
) -> List[Dict]:
    """
    Generate math MCQs for a given subject code and unit name.
    provider: 'openai' or 'google'
    difficulty: 'easy', 'medium', 'hard'
    """

    # Load the processed math data - USING CACHE
    syllabus_structure, segregated_questions, faiss_metadata, faiss_index = get_faiss_data()

    # Get syllabus context
    syllabus_context = get_syllabus_context(
        subject_code, unit_name, syllabus_structure)

    # Get existing questions for the unit using similarity search
    search_query = f"{subject_code} {unit_name} mathematics {difficulty}"
    similar_chunks = similarity_search_math(search_query, top_k=5)

    # Prepare context from similar questions
    questions_context = ""
    if similar_chunks:
        questions_context = "Most Relevant Previous Questions:\n"
        for i, chunk in enumerate(similar_chunks[:3]):
            questions_context += f"{i+1}. {chunk['chunk'][:200]}...\n"
    else:
        # Fallback to unit questions if similarity search fails
        print("⚠️  Using fallback method (unit questions)")
        unit_questions = get_unit_questions(
            subject_code, unit_name, segregated_questions)
        if unit_questions:
            questions_context = "Existing Questions from Previous Papers:\n"
            questions_context += "\n".join(
                [f"{i+1}. {q}" for i, q in enumerate(unit_questions[:5])])
        else:
            questions_context = "No existing questions found for this unit."

    context = f"""
    {syllabus_context}
    
    {questions_context}
    """

    # Use double curly braces to escape the single ones in the prompt
    prompt = f"""
    You are an expert math exam question setter specializing in engineering mathematics.
    Generate {num_mcqs} multiple-choice questions (MCQs) with 4 options each
    for the following subject unit. The questions should be at {difficulty} difficulty level.
    
    CRITICAL FOR INTEGRATION QUESTIONS:
    - Use proper integral symbols: ∫ for single, ∬ for double, ∭ for triple integrals
    - Format limits correctly: ∫_{{lower}}^{{upper}} f(x) dx
    - For multiple integrals: ∬_{{region}} f(x,y) dx dy
    - Preserve all mathematical notation exactly as it should appear
    - Use proper formatting for fractions, exponents, and special functions
    
    IMPORTANT FOR ALL MATH QUESTIONS:
    - Preserve all mathematical notation, formulas, and symbols exactly
    - Use proper mathematical formatting (subscripts, superscripts, Greek letters, etc.)
    - Include questions involving matrices, calculus, differential equations, etc. as relevant
    - Ensure options are mathematically precise
    - Focus on conceptual understanding and problem-solving
    
    Each MCQ must include:
    - "question" (the question text with proper math notation)
    - "options" (list of 4 choices, all mathematically precise)
    - "answer" (the correct option letter: A, B, C, or D)
    - "explanation" (brief explanation of the solution with mathematical reasoning)
    
    Sample Integration Question Format:
    Question: "Evaluate the double integral ∬_0^1 ∫_0^2 (x² + y²) dy dx"
    Options: ["A. 2/3", "B. 4/3", "C. 8/3", "D. 16/3"]
    Answer: "C"
    Explanation: "First integrate with respect to y: ∫(x² + y²)dy = x²y + y³/3 from 0 to 2 = 2x² + 8/3. Then integrate with respect to x: ∫(2x² + 8/3)dx = 2x³/3 + 8x/3 from 0 to 1 = 2/3 + 8/3 = 10/3"
    
    Context:
    {context}
    
    Output must be valid JSON list of objects with keys: "question", "options", "answer", "explanation".
    """

    if provider == "openai":
        response = openai_client.chat.completions.create(
            model="gpt-4",  # Using GPT-4 for better math reasoning
            messages=[
                {"role": "system", "content": "You are a strict math MCQ generator. Return valid JSON without any markdown formatting. Preserve all mathematical notation exactly. Use proper integral symbols and limit formatting."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.7,
        )
        result = response.choices[0].message.content.strip()

    elif provider == "google":
        model = google_client.GenerativeModel("gemini-pro")
        response = model.generate_content(prompt)
        result = response.text.strip()

    else:
        raise ValueError("Provider must be 'openai' or 'google'")

    # Clean up result in case it contains markdown code fences
    if result.startswith("```json"):
        result = result.replace("```json", "", 1)
    if result.startswith("```"):
        result = result.replace("```", "", 1)
    if result.endswith("```"):
        result = result.rsplit("```", 1)[0]
    result = result.strip()

    # Fix backslash escaping issues that might cause JSON parsing errors
    try:
        # First try parsing as is
        mcqs = json.loads(result)
    except json.JSONDecodeError:
        # If parsing fails, try fixing common escape issues
        # This regex handles LaTeX expressions like \( and \) and other math symbols
        fixed_result = re.sub(r'\\([^"\\/bfnrtu])', r'\\\\\\1', result)
        try:
            mcqs = json.loads(fixed_result)
        except json.JSONDecodeError as e:
            # If still fails, try a more direct approach by raw-encoding the string
            try:
                # Replace all single backslashes with double backslashes except already escaped ones
                safer_result = result.replace('\\', '\\\\').replace('\\\\\\\\', '\\\\')
                mcqs = json.loads(safer_result)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON output: {result[:200]}... Error: {str(e)}")

    # Validate structure
    for mcq in mcqs:
        if not all(key in mcq for key in ["question", "options", "answer", "explanation"]):
            raise ValueError("Missing required keys in MCQ structure")
        if len(mcq["options"]) != 4:
            raise ValueError("Each MCQ must have exactly 4 options")

    # Apply math validation filter (which now includes integral notation fixing)
    validated_mcqs = math_validation_filter(mcqs)

    print(
        f"✅ Generated {len(mcqs)} MCQs, {len(validated_mcqs)} passed math validation")

    return validated_mcqs

def normalize_code(code: str) -> str:
    """Normalize subject code input"""
    return code.strip().upper()


def normalize_unit(unit: str, available_units: List[str]) -> str:
    """
    Normalize the unit name entered by user.
    Tries case-insensitive match against available units.
    """
    unit_clean = unit.strip().lower()
    for u in available_units:
        if u.lower() == unit_clean:
            return u  # return the exact key from JSON
    raise ValueError(
        f"Unit {unit} not found. Available units: {available_units}")


def get_available_subjects_units():
    """Get list of available subjects and their units"""
    try:
        syllabus_structure, segregated_questions, _, _ = get_faiss_data()

        available_data = {}
        for subject_code in segregated_questions.keys():
            if subject_code in syllabus_structure:
                subject_data = syllabus_structure[subject_code]
                if isinstance(subject_data, dict):
                    subject_name = subject_data.get("subject", "Unknown Subject")
                else:
                    subject_name = "Unknown Subject"
                    print(f"Warning: Subject data for {subject_code} is not a dictionary")
                
                if isinstance(segregated_questions[subject_code], dict):
                    available_units = list(segregated_questions[subject_code].keys())
                else:
                    available_units = []
                    print(f"Warning: Units data for {subject_code} is not a dictionary")
                
                available_data[subject_code] = {
                    "subject_name": subject_name,
                    "units": available_units
                }

        return available_data
    except Exception as e:
        print(f"Error loading available subjects: {e}")
        return {}


def main():
    """Main function to interactively generate math MCQs"""
    print("🧮 Math MCQ Generator (Enhanced with Integral Notation Fix)")
    print("=" * 50)

    # Check metadata structure first
    check_faiss_metadata_structure()
    print()

    # Show available subjects and units
    available_data = get_available_subjects_units()
    if not available_data:
        print("❌ No processed math data found. Please run math_processor.py first.")
        return

    print("\nAvailable Subjects:")
    for code, data in available_data.items():
        print(f"  {code}: {data['subject_name']}")
        print(
            f"    Units: {', '.join(data['units'][:3])}{'...' if len(data['units']) > 3 else ''}")

    print("\n" + "=" * 50)

    # Get user input
    subject_code = normalize_code(input("Enter Subject Code: "))

    if subject_code not in available_data:
        print(f"❌ Subject code {subject_code} not found.")
        return

    available_units = available_data[subject_code]["units"]
    print(f"Available units for {subject_code}: {available_units}")

    unit_name_input = input("Enter Unit: ").strip()

    try:
        unit_name = normalize_unit(unit_name_input, available_units)
    except ValueError as e:
        print(e)
        return

    # Get additional parameters
    try:
        num_mcqs = int(
            input("Number of MCQs to generate (default 5): ") or "5")
        difficulty = input(
            "Difficulty level (easy/medium/hard, default medium): ").strip().lower() or "medium"
        if difficulty not in ["easy", "medium", "hard"]:
            print("Invalid difficulty. Using 'medium'.")
            difficulty = "medium"
    except ValueError:
        num_mcqs = 5
        difficulty = "medium"

    provider = input(
        "Use Gemini or OpenAI? (g/o, default o): ").strip().lower() or "o"
    provider_name = "google" if provider == "g" else "openai"

    try:
        if provider_name == "openai":
            print("⚡ Generating Math MCQs using OpenAI GPT-4 with similarity search")
            mcqs = generate_math_mcqs(
                subject_code, unit_name,
                provider="openai",
                num_mcqs=num_mcqs,
                difficulty=difficulty
            )
        else:
            print("⚡ Generating Math MCQs using Google Gemini with similarity search")
            mcqs = generate_math_mcqs(
                subject_code, unit_name,
                provider="google",
                num_mcqs=num_mcqs,
                difficulty=difficulty
            )

        # Save to file
        output_filename = f"{subject_code}_{unit_name.replace(' ', '_')}_math_mcqs_{provider_name}.json"
        output_path = os.path.join(OUTPUT_DIR, output_filename)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(mcqs, f, indent=2, ensure_ascii=False)

        print(f"\n✅ Generated {len(mcqs)} validated MCQs successfully!")
        print(f"📁 Saved to: {output_path}")

        # Display sample
        if mcqs:
            print("\n" + "=" * 50)
            print("Sample Generated MCQ:")
            print("=" * 50)
            sample = mcqs[0]
            print(f"Q: {sample['question']}")
            print("\nOptions:")
            for opt in sample['options']:
                print(f"  {opt}")
            print(f"\nAnswer: {sample['answer']}")
            print(f"Explanation: {sample['explanation']}")
        else:
            print("❌ No valid MCQs generated after math validation")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        print(f"Debug info: {traceback.format_exc()}")


if __name__ == "__main__":
    main()