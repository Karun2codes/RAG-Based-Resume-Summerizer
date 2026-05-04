import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Load environment variables
load_dotenv()

# Initialize ChatGroq
llm = ChatGroq(
    api_key=os.getenv('GROQ_API_KEY'),
    model_name="llama-3.1-8b-instant",
    temperature=0.1
)

def get_rag_chain(retriever):
    """
    Creates a RAG chain using LCEL (LangChain Expression Language).
    This is the modern way to build chains and avoids missing module issues.
    """
    template = """
    You are an expert HR assistant specializing in resume analysis. 
    Use the following pieces of extracted context from a resume to answer the question or provide a summary.
    If you don't know the answer, just say you don't know, don't try to make up an answer.

    Context: {context}
    Question: {question}

    Answer:
    """
    prompt = ChatPromptTemplate.from_template(template)
    
    # Define the chain
    chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain

def summarize_resume_rag(retriever):
    """
    Summarizes the resume using a RAG approach.
    """
    chain = get_rag_chain(retriever)
    query = "Provide a concise and professional summary of this resume, highlighting key skills, experience, and education."
    # For LCEL, we use invoke directly
    return chain.invoke(query)

def answer_resume_question(retriever, question):
    """
    Answers a specific question about the resume using RAG.
    """
    chain = get_rag_chain(retriever)
    return chain.invoke(question)
