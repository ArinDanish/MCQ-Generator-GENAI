# MCQ Generator - Usage Guide

## Overview
This project contains multiple MCQ generation pipelines for different types of content:
- **Figure-based questions** (engineering diagrams, images)
- **Math-heavy questions** (calculus, matrices, integrals)
- **General subject questions** (batch processing by branch/subject/unit)

---

## Prerequisites

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Environment Setup
Create a `.env` file in the project root with your API keys:
```env
OPENAI_API_KEY=your_openai_api_key_here
GOOGLE_API_KEY=your_google_api_key_here
```

### 3. Required Folders
Ensure these directories exist:
- `extracted_figures/` - for figure images
- `data/CE/` and `data/CSE/` - for branch-specific data
- `math_processed_data/` - for math question processing
- `math_mcqs_output/` - for generated math MCQs

---

## Pipeline 1: Figure-Based MCQ Generation

### Step 1: Preprocess Figure Questions
This builds a FAISS index for questions with figures/diagrams.

```bash
python figure_preprocessing.py
```

**What it does:**
- Loads questions from `cleaned_questions_with_figures.json`
- Fixes figure paths and validates images in `extracted_figures/`
- Creates embeddings using `text-embedding-3-large` (3072-d)
- Saves FAISS index to `faiss_index_gpt4o.idx`
- Saves metadata to `metadata_gpt4o.json`

**Requirements:**
- `cleaned_questions_with_figures.json` must exist
- Images should be in `extracted_figures/` folder
- OpenAI API key in `.env`

### Step 2: Generate Figure-Based MCQs
```bash
python figure_llm.py
```

**What it does:**
- Interactive prompt for topic/concept (e.g., "wedge friction diagram")
- Searches FAISS index for relevant figure-based questions
- Generates MCQs using GPT-4o with image context
- Optionally generates new figures using DALL-E
- Saves results to `generated_mcqs.json`
- Saves generated images to `generated_figures/`

**Interactive Flow:**
1. Enter your topic/concept when prompted
2. System retrieves top 3 matching chunks with figures
3. Automatically generates MCQ with image support
4. MCQ saved with both original and generated figure references

---

## Pipeline 2: Math MCQ Generation

### Step 1: Preprocess Math Questions
This extracts and classifies math questions from PDFs.

```bash
python math_preprocessing.py
```

**Configuration (edit in file):**
```python
QUESTION_PAPER_PATH = r"path/to/your/question_paper.pdf"
SYLLABUS_PDF_PATH = r"path/to/your/syllabus.pdf"
OUTPUT_DIR = "math_processed_data"
```

**What it does:**
- Extracts text from question paper PDFs using PyMuPDF
- Cleans watermarks and headers
- Uses GPT-4o to extract questions with math notation
- Processes syllabus to extract subjects, units, topics
- Classifies questions by subject and unit using LLM
- Creates FAISS index with embeddings
- Preserves mathematical notation (matrices, integrals, equations)

**Outputs:**
- `math_processed_data/cleaned_questions_integrated.txt`
- `math_processed_data/extracted_text_debug_integrated.txt`
- `math_processed_data/faiss_index.idx`
- `math_processed_data/faiss_metadata.json`
- `math_processed_data/segregated_questions.json`
- `math_processed_data/subjects_units.json`

### Step 2: Generate Math MCQs
```bash
python math_llm.py
```

**Interactive Flow:**
1. Enter subject code (e.g., MA101BS)
2. Enter unit name (e.g., "Unit I")
3. Choose provider: OpenAI (o) or Google Gemini (g)
4. Choose difficulty: easy/medium/hard
5. Specify number of MCQs to generate

**Features:**
- Preserves mathematical notation (∫, ∬, ∭, matrices, etc.)
- Uses FAISS similarity search for context
- Validates mathematical content
- Fixes integral notation automatically
- Saves to `math_mcqs_output/`

**Example:**
```
Subject Code: MA101BS
Unit Name: Unit I
Provider (openai/google): openai
Difficulty (easy/medium/hard): medium
Number of MCQs: 5
```

---

## Pipeline 3: Batch MCQ Generation (Branch-wise)

### Step 1: Preprocess by Branch
This processes questions for specific engineering branches (CE, CSE, etc.).

```bash
python preprocessing_batch.py
```

**Configuration (edit in file):**
```python
QUESTIONS_DIR = "path/to/question_papers/"
SYLLABUS_PDF = "path/to/syllabus.pdf"
BRANCH = "CE"  # or "CSE"
OUTPUT_DIR = "data/CE/"
```

**What it does:**
- Extracts questions from multiple PDF files
- Matches PDFs to subjects using filename and content
- Preserves mathematical formatting (LaTeX, matrices)
- Classifies questions by subject code and unit
- Creates branch-specific FAISS index
- Extracts syllabus structure with units and topics

**Outputs:**
- `data/{BRANCH}/segregated_questions_{BRANCH}.json`
- `data/{BRANCH}/subjects_units_{BRANCH}.json`
- `data/{BRANCH}/faiss_index_{BRANCH}.idx`
- `data/{BRANCH}/faiss_metadata_{BRANCH}.json`

### Step 2: Generate MCQs (Interactive)
```bash
python llm_batch.py
```

**Interactive Flow:**
1. **Select Branch:** CE or CSE
2. **Select Year/Semester:** 1st Year 1st Sem through 4th Year 2nd Sem
3. **Select Subject:** Choose from available subjects
4. **Select Unit:** Choose specific unit or "All Units"
5. **Select Engine:** Gemini (g) or OpenAI (o)

**Example Session:**
```
Select Branch:
1. CE
2. CSE
Choice: 1

Select Year & Semester:
1. 1st Year - 1st Sem
2. 1st Year - 2nd Sem
...
Choice: 1

Subjects in 1st Year - 1st Sem (CE):
1. MATRICES AND CALCULUS (MA101BS)
2. APPLIED PHYSICS (PH102BS)
...
Subject choice: 1

Select Unit:
1. Unit I
2. Unit II
...
6. All Units
Unit choice: 1

Use Gemini or OpenAI? (g/o): o
```

---

## File Descriptions

### Core Processing Files

| File | Purpose |
|------|---------|
| `figure_preprocessing.py` | Build FAISS index for figure-based questions |
| `figure_llm.py` | Generate MCQs from figure-aware chunks |
| `math_preprocessing.py` | Extract & classify math questions from PDFs |
| `math_llm.py` | Generate math MCQs with proper notation |
| `preprocessing_batch.py` | Batch process questions by branch |
| `llm_batch.py` | Interactive MCQ generation by branch/subject/unit |

### Data Files

| File | Contains |
|------|----------|
| `cleaned_questions_with_figures.json` | Questions with figure references |
| `faiss_index_gpt4o.idx` | FAISS index for figure questions |
| `metadata_gpt4o.json` | Metadata for figure chunks |
| `generated_mcqs.json` | Generated MCQs output |

### Output Directories

| Directory | Purpose |
|-----------|---------|
| `extracted_figures/` | Original figure images |
| `generated_figures/` | AI-generated figure images |
| `math_processed_data/` | Math question processing output |
| `math_mcqs_output/` | Generated math MCQs |
| `data/CE/` | Civil Engineering branch data |
| `data/CSE/` | Computer Science branch data |

---

## Common Issues & Solutions

### Issue: "OPENAI_API_KEY not found"
**Solution:** Create `.env` file with your API key:
```bash
echo "OPENAI_API_KEY=sk-..." > .env
```

### Issue: "Image not found" warnings
**Solution:** Check that images are in `extracted_figures/` folder and paths match metadata

### Issue: JSON parsing errors in MCQ generation
**Solution:** The code includes automatic JSON cleanup, but if errors persist:
- Check API response format
- Reduce `num_mcqs` parameter
- Try different provider (OpenAI vs Gemini)

### Issue: Dimension mismatch in FAISS search
**Solution:** The code automatically handles this by padding/truncating embeddings

### Issue: No results from semantic search
**Solution:** 
- Verify FAISS index was built successfully
- Check metadata file exists
- Try broader search query

---

## Advanced Usage

### Customizing Embedding Models
Edit in respective files:
```python
EMBEDDING_MODEL = "text-embedding-3-large"  # or "text-embedding-3-small"
```

### Customizing LLM Models
Edit in respective files:
```python
LLM_MODEL = "gpt-4o"  # or "gpt-4", "gpt-3.5-turbo"
```

### Adjusting Search Parameters
```python
top_k = 5  # Number of similar chunks to retrieve
temperature = 0.7  # LLM creativity (0.0-1.0)
```

### Batch Processing Multiple Units
Modify `llm_batch.py` to select "All Units" option

---

## Workflow Recommendations

### For Figure-Heavy Content (Mechanical Engineering, etc.)
1. Run `figure_preprocessing.py` once to build index
2. Use `figure_llm.py` interactively for MCQ generation
3. Review generated figures in `generated_figures/`

### For Math-Heavy Content (Calculus, Linear Algebra, etc.)
1. Configure paths in `math_preprocessing.py`
2. Run preprocessing to extract and classify questions
3. Use `math_llm.py` to generate MCQs with proper notation
4. Verify mathematical symbols are preserved correctly

### For Systematic Batch Generation
1. Organize PDFs by subject in question directory
2. Run `preprocessing_batch.py` for each branch
3. Use `llm_batch.py` for interactive generation across subjects/units
4. Export results for exam paper creation

---

## API Usage & Costs

### OpenAI API Calls
- **Embeddings:** `text-embedding-3-large` (~$0.13 per 1M tokens)
- **LLM:** `gpt-4o` (~$5 per 1M input tokens, ~$15 per 1M output tokens)
- **Images:** DALL-E 3 (~$0.04 per image)

### Google Gemini API Calls
- **LLM:** `gemini-pro` (free tier available)

### Cost Optimization Tips
1. Use `text-embedding-3-small` instead of `large` for embeddings
2. Use `gpt-3.5-turbo` for simpler questions
3. Cache FAISS indices to avoid rebuilding
4. Batch API calls when possible

---

## Contributing

When adding new features:
1. Follow existing code structure
2. Add error handling and logging
3. Update this guide with usage instructions
4. Test with sample data before committing

---

## Support

For issues or questions:
1. Check logs for detailed error messages
2. Verify all file paths and environment variables
3. Ensure API keys have sufficient credits
4. Review the code comments for specific functions

---

**Last Updated:** November 26, 2025
