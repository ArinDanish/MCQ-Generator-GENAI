🎯 MCQ Generator – Usage Guide

AI-powered MCQ generation system supporting:

🖼️ Figure-based questions (engineering diagrams, images)

➗ Math-heavy questions (calculus, matrices, integrals)

🏫 Branch-wise batch generation (CE, CSE, etc.)

📌 Overview

This project provides multiple pipelines for generating high-quality Multiple Choice Questions (MCQs) using:

OpenAI (GPT-4o, embeddings)

Google Gemini

FAISS semantic search

PDF processing

Image-based context understanding

⚙️ Prerequisites
1️⃣ Install Dependencies
pip install -r requirements.txt
2️⃣ Environment Setup

Create a .env file in the project root:

OPENAI_API_KEY=your_openai_api_key_here
GOOGLE_API_KEY=your_google_api_key_here

⚠️ Do NOT commit your .env file

Add to .gitignore:

.env
*.json
.venv/
3️⃣ Required Folder Structure

Ensure the following directories exist:

extracted_figures/
generated_figures/
math_processed_data/
math_mcqs_output/
data/CE/
data/CSE/
🖼️ Pipeline 1: Figure-Based MCQ Generation
Step 1: Preprocess Figure Questions
python figure_preprocessing.py
What It Does

Loads cleaned_questions_with_figures.json

Validates images from extracted_figures/

Generates embeddings (text-embedding-3-large, 3072-d)

Builds FAISS index → faiss_index_gpt4o.idx

Saves metadata → metadata_gpt4o.json

Step 2: Generate Figure-Based MCQs
python figure_llm.py
Interactive Flow

Enter topic (e.g., wedge friction diagram)

Retrieves top 3 relevant figure-based chunks

Generates MCQ using GPT-4o + image context

Optionally generates new figures (DALL·E)

Saves:

generated_mcqs.json

generated_figures/

➗ Pipeline 2: Math MCQ Generation
Step 1: Preprocess Math Questions
python math_preprocessing.py
Configure Inside File
QUESTION_PAPER_PATH = r"path/to/question_paper.pdf"
SYLLABUS_PDF_PATH = r"path/to/syllabus.pdf"
OUTPUT_DIR = "math_processed_data"
What It Does

Extracts text from PDFs (PyMuPDF)

Cleans headers/watermarks

Extracts math questions using GPT-4o

Classifies by subject & unit

Preserves math notation (∫, ∬, ∭, matrices)

Creates FAISS index

Output Files
math_processed_data/
├── cleaned_questions_integrated.txt
├── extracted_text_debug_integrated.txt
├── faiss_index.idx
├── faiss_metadata.json
├── segregated_questions.json
└── subjects_units.json
Step 2: Generate Math MCQs
python math_llm.py
Interactive Input
Subject Code: MA101BS
Unit Name: Unit I
Provider (openai/google): openai
Difficulty (easy/medium/hard): medium
Number of MCQs: 5
Features

Preserves advanced math notation

Uses semantic FAISS search

Validates equations

Auto-fixes integral formatting

Saves to math_mcqs_output/

🏫 Pipeline 3: Batch MCQ Generation (Branch-Wise)
Step 1: Preprocess by Branch
python preprocessing_batch.py
Configuration
QUESTIONS_DIR = "path/to/question_papers/"
SYLLABUS_PDF = "path/to/syllabus.pdf"
BRANCH = "CE"  # or CSE
OUTPUT_DIR = "data/CE/"
What It Does

Extracts questions from multiple PDFs

Matches subjects using filename + content

Preserves LaTeX formatting

Classifies by subject code & unit

Creates branch-specific FAISS index

Outputs
data/{BRANCH}/
├── segregated_questions_{BRANCH}.json
├── subjects_units_{BRANCH}.json
├── faiss_index_{BRANCH}.idx
└── faiss_metadata_{BRANCH}.json
Step 2: Generate MCQs (Interactive)
python llm_batch.py
Example Flow
Select Branch: CE
Select Semester: 1st Year - 1st Sem
Select Subject: MATRICES AND CALCULUS (MA101BS)
Select Unit: Unit I
Engine: OpenAI
📂 Core Files
File	Purpose
figure_preprocessing.py	Build figure FAISS index
figure_llm.py	Generate figure-based MCQs
math_preprocessing.py	Extract math questions
math_llm.py	Generate math MCQs
preprocessing_batch.py	Batch processing by branch
llm_batch.py	Interactive branch-wise MCQ generation
🚨 Common Issues
❌ OPENAI_API_KEY not found

Create .env file properly.

❌ Image not found

Ensure images exist in extracted_figures/.

❌ FAISS dimension mismatch

Auto-handled by padding/truncation.

❌ No semantic results

Ensure FAISS index exists

Check metadata file

Use broader query

🔧 Advanced Configuration
Embedding Model
EMBEDDING_MODEL = "text-embedding-3-large"
LLM Model
LLM_MODEL = "gpt-4o"
Search & Creativity
top_k = 5
temperature = 0.7
💰 API Usage & Cost
OpenAI
Service	Approx Cost
text-embedding-3-large	~$0.13 / 1M tokens
gpt-4o input	~$5 / 1M tokens
gpt-4o output	~$15 / 1M tokens
DALL·E 3	~$0.04 / image
Google Gemini

gemini-pro

Free tier available

💡 Cost Optimization Tips

Use text-embedding-3-small

Use gpt-3.5-turbo for simpler tasks

Cache FAISS indices

Batch API calls

🔐 Security Best Practices

Never commit service account JSON keys

Use .env for API keys

Add to .gitignore:

.env
*.json
.venv/
desktop.ini
🏗️ Recommended Workflow
For Figure-Heavy Subjects

Run figure_preprocessing.py

Use figure_llm.py

Review generated figures

For Math Subjects

Run math_preprocessing.py

Use math_llm.py

Verify symbol correctness

For Full Branch Processing

Organize PDFs

Run preprocessing_batch.py

Generate via llm_batch.py

🤝 Contributing

When adding features:

Follow existing code structure

Add error handling

Update README

Test before committing

🛠️ Support Checklist

Check logs

Verify paths

Confirm API credits

Read inline comments

📅 Last Updated

November 26, 2025

