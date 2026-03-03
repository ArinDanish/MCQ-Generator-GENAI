import os
import json
import re
import faiss
import numpy as np
from typing import List, Dict
from openai import OpenAI
from google import genai
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configuration
PROCESSED_DATA_DIR = "applied_mechanics_processed"
OUTPUT_DIR = "applied_mechanics_mcqs_output"
FIGURES_DIR = os.path.join(PROCESSED_DATA_DIR, "figures")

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
        _FAISS_CACHE = load_applied_mechanics_data()
    return _FAISS_CACHE

def load_applied_mechanics_data():
    """Load the processed applied mechanics data"""
    try:
        # Load syllabus structure
        syllabus_path = os.path.join(PROCESSED_DATA_DIR, "syllabus_structure.json")
        with open(syllabus_path, "r", encoding="utf-8") as f:
            syllabus_structure = json.load(f)

        # Load segregated questions
        segregated_path = os.path.join(PROCESSED_DATA_DIR, "segregated_questions.json")
        with open(segregated_path, "r", encoding="utf-8") as f:
            segregated_questions = json.load(f)

        # Load figure mapping
        figure_mapping_path = os.path.join(PROCESSED_DATA_DIR, "figure_mapping.json")
        with open(figure_mapping_path, "r", encoding="utf-8") as f:
            figure_mapping = json.load(f)

        # Load extracted figures info
        figures_info_path = os.path.join(PROCESSED_DATA_DIR, "extracted_figures.json")
        with open(figures_info_path, "r", encoding="utf-8") as f:
            extracted_figures = json.load(f)

        # Load FAISS metadata and index
        faiss_meta_path = os.path.join(PROCESSED_DATA_DIR, "faiss_metadata.json")
        with open(faiss_meta_path, "r", encoding="utf-8") as f:
            faiss_metadata = json.load(f)

        # Load FAISS index
        faiss_index_path = os.path.join(PROCESSED_DATA_DIR, "faiss_index.idx")
        faiss_index = faiss.read_index(faiss_index_path)

        print("✅ Loaded Applied Mechanics data successfully")
        return syllabus_structure, segregated_questions, figure_mapping, extracted_figures, faiss_metadata, faiss_index

    except FileNotFoundError as e:
        raise FileNotFoundError(
            f"Applied Mechanics processed data not found. Please run the processing script first. Error: {e}")

def get_embedding(text: str) -> np.ndarray:
    """Get embedding for text using OpenAI"""
    resp = openai_client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    emb = np.array(resp.data[0].embedding, dtype=np.float32)
    return emb / np.linalg.norm(emb)

def similarity_search_applied_mechanics(query: str, top_k: int = 5) -> List[Dict]:
    """Perform similarity search on applied mechanics questions"""
    try:
        _, _, _, _, faiss_metadata, faiss_index = get_faiss_data()

        # Handle metadata structure
        metadata_list = None
        if isinstance(faiss_metadata, list):
            metadata_list = faiss_metadata
        elif isinstance(faiss_metadata, dict) and "metadata" in faiss_metadata:
            metadata_list = faiss_metadata["metadata"]
        else:
            print(f"⚠️ Unknown metadata structure: {type(faiss_metadata)}")
            return []

        if not metadata_list:
            print("⚠️ Empty metadata list")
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
        print(f"⚠️ Similarity search failed: {e}")
        return []

def get_figure_context(figure_mapping: Dict, extracted_figures: Dict) -> str:
    """Create context about available figures for the LLM"""
    figure_context = "Available Figures for Reference:\n"
    
    for ref, fig_data in figure_mapping.items():
        figure_id = fig_data['figure_id']
        if figure_id in extracted_figures:
            fig_info = extracted_figures[figure_id]
            caption = fig_info.get('caption', 'No caption available')
            figure_context += f"- {ref}: {caption}\n"
    
    return figure_context

def contains_applied_mechanics_keywords(text: str) -> bool:
    """Check if text contains applied mechanics keywords"""
    mechanics_keywords = [
        # Statics
        'force', 'moment', 'equilibrium', 'reaction', 'support', 'friction',
        'wedge', 'ladder', 'tension', 'compression', 'bracket', 'hinge',
        'pin', 'cable', 'pulley',
        
        # Centroids and Moments
        'centroid', 'center of gravity', 'moment of inertia', 'parallel axis',
        'perpendicular axis', 'product of inertia', 'mass moment',
        
        # Kinematics and Kinetics
        'velocity', 'acceleration', 'projectile', 'collision', 'momentum',
        'energy', 'work', 'power', 'impulse', 'coefficient of restitution',
        
        # Virtual Work
        'virtual work', 'beam', 'frame', 'truss', 'method of sections',
        
        # General
        'determine', 'calculate', 'find', 'compute', 'analyze'
    ]
    
    text_lower = text.lower()
    return any(keyword in text_lower for keyword in mechanics_keywords)

def validate_applied_mechanics_mcq(mcq: Dict) -> bool:
    """Validate if MCQ is relevant to applied mechanics"""
    question = mcq.get('question', '')
    
    # Check for mechanics content
    if not contains_applied_mechanics_keywords(question):
        return False
    
    # Check question completeness
    if len(question.split()) < 5:
        return False
    
    # Check options structure
    options = mcq.get('options', [])
    if len(options) != 4:
        return False
    
    # Check answer validity
    answer = mcq.get('answer', '').upper()
    if answer not in ['A', 'B', 'C', 'D']:
        return False
    
    return True

def generate_applied_mechanics_mcqs(
    unit_name: str,
    provider: str = "openai",
    num_mcqs: int = 5,
    difficulty: str = "medium",
    include_figures: bool = True
) -> List[Dict]:
    """
    Generate Applied Mechanics MCQs for a given unit with figure alignment
    """
    
    # Load the processed data
    syllabus_structure, segregated_questions, figure_mapping, extracted_figures, faiss_metadata, faiss_index = get_faiss_data()
    
    subject_code = "CE182AA"
    
    # Get syllabus context
    syllabus_context = ""
    if subject_code in syllabus_structure:
        subject_data = syllabus_structure[subject_code]
        subject_name = subject_data.get("subject", "Applied Mechanics")
        units = subject_data.get("units", {})
        
        if unit_name in units:
            syllabus_context = f"""
Subject: {subject_name} ({subject_code})
Unit: {unit_name}
Syllabus Topics: {units[unit_name]}
"""
    
    # Get existing questions for context
    search_query = f"{unit_name} applied mechanics {difficulty}"
    similar_chunks = similarity_search_applied_mechanics(search_query, top_k=5)
    
    questions_context = ""
    if similar_chunks:
        questions_context = "Most Relevant Previous Questions:\n"
        for i, chunk in enumerate(similar_chunks[:3]):
            questions_context += f"{i+1}. {chunk['chunk'][:200]}...\n"
    
    # Get figure context
    figure_context = ""
    if include_figures and figure_mapping:
        figure_context = get_figure_context(figure_mapping, extracted_figures)
    
    # Prepare the complete context
    context = f"""
{syllabus_context}

{questions_context}

{figure_context}
"""
    
    prompt = f"""
You are an expert Applied Mechanics exam question setter specializing in civil engineering.
Generate {num_mcqs} multiple-choice questions (MCQs) with 4 options each for the unit: {unit_name}.
The questions should be at {difficulty} difficulty level and relevant to Applied Mechanics.

CRITICAL REQUIREMENTS FOR APPLIED MECHANICS:
1. Questions must involve real engineering scenarios (structures, machines, mechanisms)
2. Include questions that reference diagrams/figures when appropriate
3. Use proper engineering terminology and units
4. Focus on practical problem-solving and conceptual understanding
5. Include calculations where appropriate

FIGURE ALIGNMENT GUIDELINES:
- If a question logically requires a diagram (e.g., truss analysis, beam loading, pulley systems),
  include a figure reference like [FIGURE: Diagram needed for truss analysis]
- Reference specific figure types that would help solve the problem
- For questions that don't need figures, don't include figure references

Each MCQ must include:
- "question" (the question text with proper engineering notation)
- "options" (list of 4 choices, all technically precise)
- "answer" (the correct option letter: A, B, C, or D)
- "explanation" (brief engineering explanation of the solution)
- "figure_reference" (optional: description of what figure would be helpful, if applicable)

Sample Applied Mechanics Question Format:
Question: "A simply supported beam of length 6m carries a point load of 10kN at its center. What is the maximum bending moment?"
Options: ["A. 15 kN·m", "B. 20 kN·m", "C. 25 kN·m", "D. 30 kN·m"]
Answer: "A"
Explanation: "For a simply supported beam with central point load, maximum bending moment = (P×L)/4 = (10×6)/4 = 15 kN·m"
Figure_reference: "Beam loading diagram showing simply supported beam with central point load"

Context:
{context}

Output must be valid JSON list of objects with keys: "question", "options", "answer", "explanation", "figure_reference".
"""

    if provider == "openai":
        response = openai_client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": "You are a strict Applied Mechanics MCQ generator. Return valid JSON without any markdown formatting. Include figure references where diagrams would be helpful."},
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

    # Clean up result
    if result.startswith("```json"):
        result = result.replace("```json", "", 1)
    if result.startswith("```"):
        result = result.replace("```", "", 1)
    if result.endswith("```"):
        result = result.rsplit("```", 1)[0]
    result = result.strip()

    try:
        # Parse JSON
        mcqs = json.loads(result)
        
        # Validate structure and filter
        validated_mcqs = []
        for mcq in mcqs:
            if validate_applied_mechanics_mcq(mcq):
                # Ensure figure_reference key exists
                if 'figure_reference' not in mcq:
                    mcq['figure_reference'] = ""
                validated_mcqs.append(mcq)
        
        print(f"✅ Generated {len(mcqs)} MCQs, {len(validated_mcqs)} passed validation")
        return validated_mcqs

    except json.JSONDecodeError as e:
        # Try to fix common JSON issues
        try:
            # Fix escape sequences
            fixed_result = re.sub(r'\\([^"\\/bfnrtu])', r'\\\\\\1', result)
            mcqs = json.loads(fixed_result)
            
            validated_mcqs = []
            for mcq in mcqs:
                if validate_applied_mechanics_mcq(mcq):
                    if 'figure_reference' not in mcq:
                        mcq['figure_reference'] = ""
                    validated_mcqs.append(mcq)
            
            return validated_mcqs
            
        except json.JSONDecodeError:
            raise ValueError(f"Invalid JSON output: {result[:200]}... Error: {str(e)}")

def get_available_units():
    """Get list of available units from processed data"""
    try:
        syllabus_structure, segregated_questions, _, _, _, _ = get_faiss_data()
        
        subject_code = "CE182AA"
        if subject_code in segregated_questions:
            units = list(segregated_questions[subject_code].keys())
            # Filter out unit_unknown
            return [unit for unit in units if unit != "unit_unknown"]
        
        return []
    except Exception as e:
        print(f"Error loading available units: {e}")
        return []

def normalize_unit(unit: str, available_units: List[str]) -> str:
    """Normalize unit name input"""
    unit_clean = unit.strip().lower()
    for u in available_units:
        if u.lower() == unit_clean:
            return u
    raise ValueError(f"Unit {unit} not found. Available units: {available_units}")

def main():
    """Main function to interactively generate Applied Mechanics MCQs"""
    print("🏗️ Applied Mechanics MCQ Generator with Figure Alignment")
    print("=" * 60)

    try:
        # Load data to check availability
        get_faiss_data()
    except FileNotFoundError as e:
        print(f"❌ {e}")
        return

    # Show available units
    available_units = get_available_units()
    if not available_units:
        print("❌ No units found in processed data.")
        return

    print("\nAvailable Units for Applied Mechanics:")
    for i, unit in enumerate(available_units, 1):
        print(f"  {i}. {unit}")

    print("\n" + "=" * 60)

    # Get user input
    unit_name_input = input("Enter Unit Name: ").strip()

    try:
        unit_name = normalize_unit(unit_name_input, available_units)
    except ValueError as e:
        print(e)
        return

    # Get additional parameters
    try:
        num_mcqs = int(input("Number of MCQs to generate (default 5): ") or "5")
        difficulty = input("Difficulty level (easy/medium/hard, default medium): ").strip().lower() or "medium"
        if difficulty not in ["easy", "medium", "hard"]:
            print("Invalid difficulty. Using 'medium'.")
            difficulty = "medium"
        
        include_figs = input("Include figure references? (y/n, default y): ").strip().lower() or "y"
        include_figures = include_figs == "y"
        
    except ValueError:
        num_mcqs = 5
        difficulty = "medium"
        include_figures = True

    provider = input("Use Gemini or OpenAI? (g/o, default o): ").strip().lower() or "o"
    provider_name = "google" if provider == "g" else "openai"

    try:
        if provider_name == "openai":
            print("⚡ Generating Applied Mechanics MCQs using OpenAI GPT-4")
        else:
            print("⚡ Generating Applied Mechanics MCQs using Google Gemini")
        
        mcqs = generate_applied_mechanics_mcqs(
            unit_name=unit_name,
            provider=provider_name,
            num_mcqs=num_mcqs,
            difficulty=difficulty,
            include_figures=include_figures
        )

        # Save to file
        unit_safe = unit_name.replace(' ', '_').replace('/', '_')
        output_filename = f"applied_mechanics_{unit_safe}_mcqs_{provider_name}.json"
        output_path = os.path.join(OUTPUT_DIR, output_filename)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(mcqs, f, indent=2, ensure_ascii=False)

        print(f"\n✅ Generated {len(mcqs)} validated MCQs successfully!")
        print(f"📁 Saved to: {output_path}")

        # Display sample
        if mcqs:
            print("\n" + "=" * 60)
            print("Sample Generated MCQ:")
            print("=" * 60)
            sample = mcqs[0]
            print(f"Q: {sample['question']}")
            print("\nOptions:")
            for opt in sample['options']:
                print(f"  {opt}")
            print(f"\nAnswer: {sample['answer']}")
            print(f"Explanation: {sample['explanation']}")
            if sample.get('figure_reference'):
                print(f"Figure Reference: {sample['figure_reference']}")
        else:
            print("❌ No valid MCQs generated after validation")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        print(f"Debug info: {traceback.format_exc()}")

if __name__ == "__main__":
    main()