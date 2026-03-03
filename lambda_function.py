import os
import faiss
import numpy as np
import json
from typing import List, Dict
from google import genai
from google.genai.types import GenerateContentConfig
from dotenv import load_dotenv
import boto3
import importlib.metadata as importlib_metadata
import re

# ==============================
# Load environment
# ==============================
load_dotenv()

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
#INDEX_PATH = os.path.join(DATA_DIR, "faiss_index_units.idx")
#META_PATH = os.path.join(DATA_DIR, "faiss_metadata_units.json")
INDEX_KEY = os.environ.get("INDEX_KEY", "faiss_index_units.idx")
META_KEY = os.environ.get("META_KEY", "faiss_metadata_units.json")
SUBJECTS_UNITS_KEY = os.environ.get("SUBJECTS_UNITS_KEY", "subjects_units.json")
S3_BUCKET = os.environ["S3_BUCKET"]          # S3 bucket with FAISS files
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
AWS_BEARER_TOKEN_BEDROCK = os.getenv("AWS_BEARER_TOKEN_BEDROCK")

# ==============================
# OpenAI client (detect old/new SDK)
# ==============================
try:
    openai_version = importlib_metadata.version("openai")
except importlib_metadata.PackageNotFoundError:
    raise ImportError(
        "OpenAI package is not installed. Run `pip install openai`.")

OPENAI_NEW_API = tuple(map(int, openai_version.split(".")[:2])) >= (1, 0)

if OPENAI_NEW_API:
    from openai import OpenAI
    openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
else:
    import openai
    openai.api_key = os.getenv("OPENAI_API_KEY")
    openai_client = openai

print(
    f"[INFO] Using OpenAI SDK v{openai_version} ({'new' if OPENAI_NEW_API else 'old'} API)")

# ==============================
# Google Gemini client (auto-detect model)
# ==============================
gemini_client = genai.Client(api_key=GOOGLE_API_KEY)

s3 = boto3.client("s3")



# ==============================
# AWS Bedrock (Nova Lite)
# ==============================
AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
AWS_BEARER_TOKEN = os.getenv("AWS_BEARER_TOKEN_BEDROCK")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")

if AWS_BEARER_TOKEN:
    print("[INFO] Using AWS Bearer Token for Bedrock authentication")
    bedrock = boto3.client(
        service_name="bedrock-runtime",
        region_name=AWS_REGION,
        aws_access_key_id="dummy",
        aws_secret_access_key="dummy",
        aws_session_token=AWS_BEARER_TOKEN,
    )
elif AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY:
    print("[INFO] Using AWS Access Key and Secret Key for Bedrock authentication")
    bedrock = boto3.client(
        service_name="bedrock-runtime",
        region_name=AWS_REGION,
        aws_access_key_id=AWS_ACCESS_KEY_ID,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
    )
else:
    print("[WARNING] AWS credentials not found. Nova Lite functionality will be disabled.")
    bedrock = None

def get_embedding(text: str):
    """Request embeddings for a single chunk using OpenAI."""
    response = openai_client.embeddings.create(
        model="text-embedding-3-small",  # or "text-embedding-3-large" for higher accuracy
        input=text
    )
    # response.data is a list aligned with input texts
    return np.array(response.data[0].embedding, dtype=np.float32)

def load_index_and_meta():
    """Load FAISS index and metadata, supporting both local and S3 environments."""
    # Check if running locally (files exist in data directory)
    local_index_path = os.path.join(DATA_DIR, "faiss_index_units.idx")
    local_meta_path = os.path.join(DATA_DIR, "faiss_metadata_units.json")
    local_subjects_units_path = os.path.join(DATA_DIR, "subjects_units.json")
    
    # Check if local files exist
    if (os.path.exists(local_index_path) and 
        os.path.exists(local_meta_path) and 
        os.path.exists(local_subjects_units_path)):
        print("[INFO] Using local files for development/testing")
        index_path = local_index_path
        meta_path = local_meta_path
        subjects_units_path = local_subjects_units_path
    else:
        print("[INFO] Using S3 files for AWS Lambda deployment")
        # Use S3 files for AWS Lambda
        index_path = "/tmp/faiss_index_units.idx"
        meta_path = "/tmp/faiss_metadata_units.json"
        subjects_units_path = "/tmp/subjects_units.json"
        
        # Download from S3 if not exists
        if not os.path.exists(index_path):
            s3.download_file(S3_BUCKET, INDEX_KEY, index_path)
        if not os.path.exists(meta_path):
            s3.download_file(S3_BUCKET, META_KEY, meta_path)
        if not os.path.exists(subjects_units_path):
            s3.download_file(S3_BUCKET, SUBJECTS_UNITS_KEY, subjects_units_path)

    # Load the files
    index = faiss.read_index(index_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(subjects_units_path, "r", encoding="utf-8") as f:
        subjects_units = json.load(f)
    
    print(f"[INFO] Loaded FAISS index with {index.ntotal} vectors")
    print(f"[INFO] Loaded {len(meta)} metadata entries")
    print(f"[INFO] Loaded {len(subjects_units)} subjects")
    
    return index, meta, subjects_units

def check_local_files():
    """Check which files are available locally and provide setup guidance."""
    print("=== LOCAL FILE CHECK ===")
    
    required_files = [
        ("faiss_index_units.idx", "FAISS index file"),
        ("faiss_metadata_units.json", "FAISS metadata file"),
        ("subjects_units.json", "Subjects and units configuration")
    ]
    
    local_files = []
    missing_files = []
    
    for filename, description in required_files:
        filepath = os.path.join(DATA_DIR, filename)
        if os.path.exists(filepath):
            size = os.path.getsize(filepath)
            print(f"✅ {filename} - {description} ({size:,} bytes)")
            local_files.append(filename)
        else:
            print(f"❌ {filename} - {description} (MISSING)")
            missing_files.append(filename)
    
    print(f"\nLocal files found: {len(local_files)}/{len(required_files)}")
    
    if missing_files:
        print(f"\n📋 SETUP INSTRUCTIONS FOR LOCAL TESTING:")
        print(f"To test locally, you need to place these files in the 'data' directory:")
        print(f"Data directory: {DATA_DIR}")
        print(f"Missing files:")
        for filename in missing_files:
            print(f"  - {filename}")
        print(f"\nOnce you have all files in place, the system will automatically")
        print(f"use local files instead of downloading from S3.")
        return False
    else:
        print(f"\n🎉 All required files are available for local testing!")
        return True

def load_json(filename: str):
    path = os.path.join(DATA_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{filename} not found in {DATA_DIR}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


try:
    import tiktoken

    def count_tokens(text: str, model: str = "gpt-3.5-turbo") -> int:
        try:
            enc = tiktoken.encoding_for_model(model)
        except KeyError:
            enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
except ImportError:
    print("[WARNING] tiktoken not installed. Falling back to word count for token estimation.")

    def count_tokens(text: str, model: str = "gpt-3.5-turbo") -> int:
        return len(text.split())


def _extract_first_json_array(text: str) -> str:
    """Extract the first top-level JSON array substring from text.

    Handles code fences and extra prose before/after the JSON.
    Returns empty string if none found.
    """
    if not text:
        return ""

    # Strip common code fences
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_\-]*", "", cleaned).strip()
        if cleaned.endswith("````"):
            cleaned = cleaned[:-4]
        elif cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()

    # Fast path: if it already looks like a JSON array
    if cleaned.startswith("[") and cleaned.endswith("]"):
        return cleaned

    # Find first '[' and parse until matching ']'
    start = cleaned.find("[")
    if start == -1:
        return ""

    bracket_level = 0
    in_string = False
    escape = False
    for i in range(start, len(cleaned)):
        ch = cleaned[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch == '[':
                bracket_level += 1
            elif ch == ']':
                bracket_level -= 1
                if bracket_level == 0:
                    return cleaned[start:i+1]
    return ""

def similarity_search_with_loaded_data(query: str, index, meta, top_k=3):
    """
    Perform similarity search using already loaded FAISS index and metadata.
    This is more efficient for AWS Lambda as it avoids re-downloading files.
    """
    try:
        # Get embedding for query
        emb = get_embedding(query)
        
        if not isinstance(emb, np.ndarray):
            raise ValueError(f"Expected numpy array, got {type(emb)}")
            
        # Reshape embedding to 2D array and ensure it's contiguous and float32
        emb = emb.reshape(1, -1).astype(np.float32, order='C', copy=True)
        
        # Normalize embedding using numpy instead of FAISS
        norm = np.linalg.norm(emb, axis=1, keepdims=True)
        emb = emb / norm
        emb = np.asarray(emb, dtype=np.float32, order="C")
        
        # Perform search
        D, I = index.search(emb, top_k)
        
        # Return results - meta is the list of chunks with subject/unit info
        results = [(meta[i]["chunk"], {"subject": meta[i]["subject"], "unit": meta[i]["unit"]}) for i in I[0]]
        return results
        
    except Exception as e:
        raise ValueError(f"Error in similarity search: {str(e)}")


    # Load FAISS index and metadata
    index_path = "/tmp/faiss_index_units.idx"
    meta_path = "/tmp/faiss_metadata_units.json"
    subjects_units_path = "/tmp/subjects_units.json"
    if not os.path.exists(index_path):
        s3.download_file(S3_BUCKET, INDEX_KEY, index_path)
    if not os.path.exists(meta_path):
        s3.download_file(S3_BUCKET, META_KEY, meta_path)
    if not os.path.exists(subjects_units_path):
        s3.download_file(S3_BUCKET, SUBJECTS_UNITS_KEY, subjects_units_path)
    try:
        index = faiss.read_index(index_path)
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        chunks = meta["chunks"]
        metadata = meta["metadata"]
        with open(subjects_units_path, "r", encoding="utf-8") as f:
            subjects_units = json.load(f)
    except Exception as e:
        raise ValueError(f"Failed to load FAISS index or metadata: {e}")
    try:
        emb = get_embedding(query)
        if not isinstance(emb, np.ndarray):
            raise ValueError(f"Expected numpy array, got {type(emb)}")
        emb = emb.reshape(1, -1).astype(np.float32, order='C', copy=True)
        norm = np.linalg.norm(emb, axis=1, keepdims=True)
        emb = emb / norm
        emb = np.asarray(emb, dtype=np.float32, order="C")
        D, I = index.search(emb, top_k)
        results = [(chunks[i], metadata[i]) for i in I[0]]
        return results
    except Exception as e:
        raise ValueError(f"Error in similarity search: {str(e)}")
# ==============================
# OpenAI / Gemini / Nova MCQs
# ==============================


def generate_mcqs(
    subject_code: str,
    unit_name: str,
    provider: str = "openai",
    num_mcqs: int = 5
) -> List[Dict]:
    """
    Generate MCQs for a given subject code and unit name.
    provider: 'openai' or 'google' or 'nova'
    """
    # Load data from S3 for AWS Lambda deployment
    index, meta, subjects_units = load_index_and_meta()
    subject_unit_chunks_list = meta  # The metadata is the list of chunks with subject/unit info

    if subject_code not in subjects_units:
        raise ValueError(f"Subject code {subject_code} not found")

    subj_entry = subjects_units[subject_code]
    subject_name = subj_entry["subject"]

    if unit_name not in subj_entry["units"]:
        raise ValueError(f"Unit {unit_name} not found in {subject_code}")

    syllabus_context = subj_entry["units"][unit_name]
    # matching_chunks = [item for item in subject_unit_chunks_list
    #                    if item["subject"] == subject_code and item["unit"] == unit_name]
    # if not matching_chunks:
    #     raise ValueError(
    #         f"No questions found for {subject_code} - {unit_name}")
    # questions_chunk = matching_chunks[0]["chunk"]
    
    # Use similarity search with the already loaded index and metadata
    context_chunks = similarity_search_with_loaded_data(
        f"{subject_code} {unit_name}", 
        index, 
        meta, 
        top_k=3
    )
    context_text = "\n".join([chunk for chunk, _ in context_chunks])
    
    # Print context information for debugging
    print(f"\n=== CONTEXT INFORMATION ===")
    print(f"Subject: {subject_name} ({subject_code})")
    print(f"Unit: {unit_name}")
    print(f"\n--- Syllabus Context ---")
    print(syllabus_context)
    # print(f"\n--- Questions Chunk ---")
    # print(questions_chunk)
    print(f"\n--- Similarity Search Context ---")
    print(context_text)
    print(f"=== END CONTEXT INFORMATION ===\n")
    context = f"""
    Subject: {subject_name} ({subject_code})
    Unit: {unit_name}

    Syllabus:
    {syllabus_context}

     
    Additional Context from Similarity Search:
    {context_text}
    """

    prompt = f"""
    You are an expert exam question setter.
    Generate {num_mcqs} multiple-choice questions (MCQs) with 4 options each
    for the following subject unit.

    Each MCQ must include:
    - "question"
    - "options" (list of 4 choices)
    - "answer" (the correct option)

    Context:
    {context}

    Output must be valid JSON list.
    """

    if provider == "nova":
        if bedrock is None:
            raise RuntimeError(
                "AWS Bedrock is not configured. Please set AWS credentials.")

        try:
            response = bedrock.invoke_model(
                modelId="us.amazon.nova-lite-v1:0",
                body=json.dumps({
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"text": prompt}
                            ]
                        }
                    ],
                    "inferenceConfig": {
                        "temperature": 0.7,
                        "maxTokens": 2048,
                        "topP": 0.9
                    }
                }),
                contentType="application/json",
                accept="application/json"
            )

            nova_result = json.loads(response["body"].read())
            output_sections = (
                nova_result.get("output", {})
                .get("message", {})
                .get("content", [])
            )
            output_text = ""
            if output_sections and isinstance(output_sections, list):
                first_section = output_sections[0]
                if isinstance(first_section, dict):
                    output_text = first_section.get("text", "")

            if not output_text:
                output_text = (
                    nova_result.get("results", [{}])[0].get("outputText", "")
                )

            if not output_text:
                raise RuntimeError("Empty response text from Nova Lite")

            # Estimate tokens (fallback if usage not provided)
            input_tokens = count_tokens(prompt)
            output_tokens = count_tokens(output_text)
            print("\n[Nova Lite Token Estimate]")
            usage = nova_result.get("usage") or {}
            if usage:
                print(f"Prompt tokens: {usage.get('inputTokens', 'N/A')}")
                print(f"Output tokens: {usage.get('outputTokens', 'N/A')}")
                try:
                    total_tokens = int(usage.get('inputTokens', 0)) + \
                        int(usage.get('outputTokens', 0))
                    print(f"Total tokens: {total_tokens}")
                except Exception:
                    pass
            else:
                print(f"Prompt tokens: {input_tokens}")
                print(f"Output tokens: {output_tokens}")
                print(f"Total tokens (approx): {input_tokens + output_tokens}")

            try:
                result = json.loads(output_text)
            except json.JSONDecodeError:
                extracted = _extract_first_json_array(output_text)
                if extracted:
                    result = json.loads(extracted)
                else:
                    raise

            return result
        except Exception as e:
            raise RuntimeError(f"Nova Lite generation failed: {e}")

    elif provider == "openai":
        if OPENAI_NEW_API:
            response = openai_client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a strict MCQ generator. Return valid JSON without any markdown formatting or code fences."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.7,
            )
            result = response.choices[0].message.content.strip()

            if hasattr(response, "usage") and response.usage:
                print("\n[OpenAI Token Usage]")
                print(f"Prompt tokens: {response.usage.prompt_tokens}")
                print(f"Completion tokens: {response.usage.completion_tokens}")
                print(f"Total tokens: {response.usage.total_tokens}")
        else:
            response = openai_client.ChatCompletion.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a strict MCQ generator. Return valid JSON without any markdown formatting or code fences."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.7,
            )
            result = response["choices"][0]["message"]["content"].strip()

            if "usage" in response:
                print("\n[OpenAI Token Usage]")
                print(f"Prompt tokens: {response['usage']['prompt_tokens']}")
                print(
                    f"Completion tokens: {response['usage']['completion_tokens']}")
                print(f"Total tokens: {response['usage']['total_tokens']}")

    elif provider == "google":
        response = gemini_client.models.generate_content(
            model=genai.GenerativeModel("gemini-pro"),
            contents=[prompt],
            config=GenerateContentConfig(
                temperature=0.7,
                max_output_tokens=8192
            )
        )
        result = response.text.strip() if response.text else ""

        if hasattr(response, "usage_metadata") and response.usage_metadata:
            print("\n[Gemini Token Usage]")
            print(
                f"Prompt tokens: {getattr(response.usage_metadata, 'prompt_token_count', 'N/A')}")
            print(
                f"Candidates tokens: {getattr(response.usage_metadata, 'candidates_token_count', 'N/A')}")
            print(
                f"Total tokens: {getattr(response.usage_metadata, 'total_token_count', 'N/A')}")

    else:
        raise ValueError("Provider must be 'openai', 'google', or 'nova'")

    # Clean and parse result
    if result.startswith("```json"):
        result = result.replace("```json", "", 1)
    if result.endswith("```"):
        result = result.rsplit("```", 1)[0]
    result = result.strip()

    try:
        return json.loads(result)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Invalid JSON output: {result[:200]}... Error: {str(e)}")

# ==============================
# Main
# ==============================


def test_local():
    """Test function for local development with predefined values."""
    print("=== LOCAL TESTING MODE ===")
    
    # Test with available subject and unit from the data
    test_subject = "MA101BS"
    test_unit = "Matrices"
    test_provider = "nova"  # Change to "google" or "nova" or "openai" as needed
    test_num_mcqs = 3  # Use fewer MCQs for testing
    
    print(f"Testing with:")
    print(f"  Subject: {test_subject}")
    print(f"  Unit: {test_unit}")
    print(f"  Provider: {test_provider}")
    print(f"  Number of MCQs: {test_num_mcqs}")
    print()
    
    try:
        mcqs = generate_mcqs(
            subject_code=test_subject,
            unit_name=test_unit,
            provider=test_provider,
            num_mcqs=test_num_mcqs
        )
        
        print(f"\n✅ Generated {len(mcqs)} MCQs successfully!")
        print("\n=== GENERATED MCQs ===")
        print(json.dumps(mcqs, indent=2, ensure_ascii=False))
        
    except Exception as e:
        print(f"❌ Error during testing: {e}")
        import traceback
        print(traceback.format_exc())

def lambda_function(event, context):
    """
    Lambda entry point.
    Expects event JSON like:
    {
      "subject_code": "CS101",
      "unit_name": "Unit 1",
      "provider": "openai",   # or "google" or "nova"
      "num_mcqs": 5
    }
    """
    try:
        # AWS API Gateway passes body as string → parse if needed
        body = json.loads(event["body"]) if "body" in event else event

        subject_code = body.get("subject_code", "").upper()
        unit_name = body.get("unit_name", "")
        provider = body.get("provider", "openai")
        num_mcqs = int(body.get("num_mcqs", 5))

        mcqs = generate_mcqs(subject_code, unit_name, provider, num_mcqs)

        return {
            "statusCode": 200,
            "body": json.dumps(mcqs, ensure_ascii=False)
        }

    except Exception as e:
        return {
            "statusCode": 500,
            "body": json.dumps({"error": str(e)})
        }


def main():
    print("MCQ Generation Tool")
    print("1. Interactive mode")
    print("2. Local test mode")
    print("3. Check local files")
    choice = input("Choose mode (1/2/3): ").strip()
    
    if choice == "2":
        test_local()
        return
    elif choice == "3":
        check_local_files()
        return
    
    # Interactive mode
    subject_code = input("Enter Subject: ").strip().upper()
    unit_name = input("Enter Unit: ").strip()
    engine = input(
        "Use OpenAI (o), Google Gemini (g), or Nova Lite (n)? ").strip().lower()

    try:
        if engine == "o":
            mcqs = generate_mcqs(subject_code, unit_name,
                                 provider="openai", num_mcqs=5)
        elif engine == "g":
            mcqs = generate_mcqs(subject_code, unit_name,
                                 provider="google", num_mcqs=5)
        elif engine == "n":
            mcqs = generate_mcqs(subject_code, unit_name,
                                 provider="nova", num_mcqs=5)
        else:
            print("Invalid engine choice. Use o/g/n.")
            return

        print(f"\nGenerated {len(mcqs)} MCQs successfully!")
        print(json.dumps(mcqs, indent=2, ensure_ascii=False))

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        print(traceback.format_exc())


if __name__ == "__main__":
    main()
