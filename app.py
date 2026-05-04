import os
import streamlit as st
from extract import extract_text_from_pdfs
from vector_store import create_vector_store, get_retriever
from generate import summarize_resume_rag, answer_resume_question

# Set page config for a premium look
st.set_page_config(page_title="RAG Resume Analyst", layout="wide")

# Custom CSS for aesthetics
st.markdown("""
    <style>
    .main {
        background-color: #0f172a;
        color: #f8fafc;
    }
    .stButton>button {
        width: 100%;
        border-radius: 8px;
        background-color: #3b82f6;
        color: white;
        font-weight: bold;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        background-color: #2563eb;
        transform: translateY(-2px);
    }
    .stFileUploader {
        border: 2px dashed #3b82f6;
        padding: 20px;
        border-radius: 12px;
        background-color: #1e293b;
    }
    .summary-box {
        background-color: #1e293b;
        padding: 20px;
        border-radius: 12px;
        border-left: 5px solid #3b82f6;
        margin-bottom: 20px;
    }
    h1, h2, h3 {
        color: #60a5fa;
    }
    </style>
    """, unsafe_allow_html=True)

st.title("RAG Resume Analyst")
st.write("Upload a resume to unlock AI-powered insights and chat with the candidate's profile.")

# Layout: Sidebar for upload and summary
with st.sidebar:
    st.header("Upload & Process")
    uploaded_file = st.file_uploader("Upload Resume (PDF)", type=["pdf"])
    
    if uploaded_file:
        if "vector_store" not in st.session_state or st.session_state.get("file_name") != uploaded_file.name:
            with open("temp_resume.pdf", "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            with st.spinner("Processing with RAG..."):
                try:
                    # 1. Extract
                    texts = extract_text_from_pdfs(["temp_resume.pdf"])
                    resume_text = texts[0] if texts else ""
                    
                    if resume_text.strip():
                        # 2. Create Vector Store
                        vector_store = create_vector_store(resume_text)
                        st.session_state.vector_store = vector_store
                        st.session_state.file_name = uploaded_file.name
                        
                        # 3. Generate initial summary
                        retriever = get_retriever(vector_store)
                        summary = summarize_resume_rag(retriever)
                        st.session_state.summary = summary
                        st.success("Analysis Complete!")
                    else:
                        st.error("Could not extract text.")
                except Exception as e:
                    st.error(f"Error: {e}")
                finally:
                    if os.path.exists("temp_resume.pdf"):
                        os.remove("temp_resume.pdf")

    if "summary" in st.session_state:
        st.subheader("Professional Summary")
        st.info(st.session_state.summary)
        st.download_button("Download Summary", st.session_state.summary, file_name="summary.txt")

# Main Area: Chat with Resume
if "vector_store" in st.session_state:
    st.header("Chat with the Resume")
    st.write("Ask specific questions about the candidate's skills, experience, or education.")
    
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    if prompt := st.chat_input("e.g., 'What is their experience with Python?'"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching resume..."):
                retriever = get_retriever(st.session_state.vector_store)
                response = answer_resume_question(retriever, prompt)
                st.markdown(response)
                st.session_state.messages.append({"role": "assistant", "content": response})
else:
    st.info("Please upload a resume in the sidebar to start the analysis.")

st.markdown("---")
st.caption("Architecture: RAG (FAISS + LangChain) | LLM: Llama-3.1-8b-instant via Groq")
