# Multimodal Agentic RAG Assistant

A beginner-friendly Multimodal Agentic RAG application that lets you upload PDF documents and ask questions across **text**, **tables**, and **images/charts**.

## Overview

- Extracts text pages, tables (via PyMuPDF), and embedded images from uploaded PDFs.
- Generates searchable text descriptions for charts and images using a multimodal LLM.
- Indexes document chunks, tables, and image descriptions into an in-memory ChromaDB vector store.
- Uses a LangGraph tool-calling agent to retrieve relevant context and answer questions in a Streamlit chat interface.

## Tech Stack

- **UI:** Streamlit
- **Agent Orchestration:** LangGraph
- **LLM & Embeddings Framework:** LangChain (`langchain`, `langchain-core`, `langchain-community`, `langchain-text-splitters`)
- **Models:** Google Gemini (`langchain-google-genai`) / OpenAI (`langchain-openai`)
- **Vector Store:** ChromaDB
- **PDF Parsing:** PyMuPDF (`pymupdf`) & `pypdf`

## Setup & Run

1. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .\.venv\Scripts\Activate.ps1
   # macOS/Linux:
   source .venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

4. Open the app in your browser (typically `http://localhost:8501`), select **Google Gemini** or **OpenAI**, enter your API key in the sidebar, upload PDFs, and click **Process & Index PDFs**.
