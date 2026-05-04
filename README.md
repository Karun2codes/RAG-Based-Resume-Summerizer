# 📄 RAG Resume Analyst

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-FF4B4B.svg)](https://streamlit.io/)
[![LangChain](https://img.shields.io/badge/LangChain-LCEL-brightgreen.svg)](https://python.langchain.com/)
[![Groq](https://img.shields.io/badge/LLM-Groq%20Llama--3.1-orange.svg)](https://groq.com/)

An advanced AI application that leverages **Retrieval-Augmented Generation (RAG)** to provide deep insights into resumes. Instead of just summarizing, this tool creates a searchable knowledge base of the candidate's profile, allowing for factual, grounded Q&A.

## 🌟 Key Features

- **Professional Summary**: Instant generation of structured career summaries.
- **Interactive Chat**: Query the resume for specific details using natural language.
- **Factual Grounding**: Answers are strictly based on the resume content, reducing AI hallucinations.
- **Fast Inference**: Powered by Groq's LPU technology for near-instant responses.
- **Privacy First**: Uses local embeddings (`all-MiniLM-L6-v2`) via HuggingFace.

## 🏗️ Architecture

```mermaid
graph TD
    A[PDF Resume] --> B[Text Extraction - PyMuPDF]
    B --> C[Text Chunking - LangChain]
    C --> D[Embeddings - HuggingFace]
    D --> E[Vector Store - FAISS]
    F[User Question] --> G[Similarity Search]
    E --> G
    G --> H[Contextual Prompt]
    H --> I[LLM - Llama-3.1 via Groq]
    I --> J[User Answer]
```

## 🚀 Getting Started

### Prerequisites
- Python 3.9 or higher
- A [Groq API Key](https://console.groq.com/keys)

### Installation

1. **Clone the Repo**
   ```bash
   git clone https://github.com/yourusername/Resume-Summarizer.git
   cd Resume-Summarizer
   ```

2. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set Up Environment**
   Create a `.env` file:
   ```env
   GROQ_API_KEY=your_api_key_here
   ```

4. **Run**
   ```bash
   streamlit run app.py
   ```

## 📂 Project Structure

| File | Description |
| :--- | :--- |
| `app.py` | Streamlit interface and application flow |
| `vector_store.py` | Logic for chunking, embedding, and FAISS indexing |
| `generate.py` | LangChain LCEL implementation for the RAG chain |
| `extract.py` | PDF parsing utilities |

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

