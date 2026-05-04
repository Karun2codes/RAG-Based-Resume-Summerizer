import os
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

def create_vector_store(text):
    """
    Chunks the text, creates embeddings, and stores them in a FAISS vector store.
    """
    # 1. Chunking
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
        length_function=len
    )
    chunks = text_splitter.split_text(text)
    
    # 2. Embeddings
    # Using a reliable open-source model: all-MiniLM-L6-v2
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # 3. FAISS Vector Store
    vector_store = FAISS.from_texts(chunks, embeddings)
    
    return vector_store

def get_retriever(vector_store):
    """
    Returns a retriever object from the vector store.
    """
    return vector_store.as_retriever(search_kwargs={"k": 3})
