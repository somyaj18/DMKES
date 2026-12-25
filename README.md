# DMKES — Document Matching and Keyword Analysis System

Built by [Somya Jain](https://github.com/somyaj18), AI/ML Engineer.

DMKES compares multiple PDF documents against a master document to calculate similarity percentages, extracts keywords to highlight common themes, and visualizes the results. It is a desktop tool for document verification and text analysis.

![DMKES interface](dbot%20image.png)

## Features

- PDF document reading and text extraction (PyPDF2)
- Text similarity calculation against a master document (TF-IDF + cosine similarity)
- Keyword extraction to surface common themes
- Results shown in a table and a bar chart (Matplotlib)
- Interactive chatbot powered by the Groq API

## How it works

1. Select a master PDF and one or more documents to compare in the Tkinter interface.
2. Text is extracted from each PDF and converted to TF-IDF vectors.
3. Cosine similarity scores each document against the master; keywords are extracted from the corpus.
4. Scores are displayed in a table and bar chart, and the built-in chatbot can answer questions about the analysis.

## Tech stack

- Python, Tkinter (desktop GUI)
- Pandas, NumPy, scikit-learn (TF-IDF / cosine similarity)
- PyPDF2, Matplotlib, Pillow
- Groq API (chatbot)

## Setup and run

1. Install dependencies:

   ```bash
   pip install pandas numpy scikit-learn PyPDF2 matplotlib pillow groq
   ```

2. Set your Groq API key as an environment variable (never hard-code it or commit it to the repository). See `.env.example` for the variable name:

   ```bash
   # macOS / Linux
   export GROQ_API_KEY=your_groq_api_key_here

   # Windows PowerShell
   $env:GROQ_API_KEY="your_groq_api_key_here"
   ```

3. Run the app:

   ```bash
   python app.py
   ```

> ⚠️ Security note: a Groq API key was previously committed to this repository. That key must be treated as compromised — revoke/rotate it in the Groq Console and use a fresh key via the `GROQ_API_KEY` environment variable. Removing a key from the latest code does not remove it from git history, so rotation is essential.

The exploratory analysis behind the tool is in [`document matching.ipynb`](document%20matching.ipynb).

## Author

**Somya Jain** — AI/ML Engineer · [GitHub](https://github.com/somyaj18) · [LinkedIn](https://www.linkedin.com/in/somya-jain-142630250/)
