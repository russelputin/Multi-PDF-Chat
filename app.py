import streamlit as st
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import google.generativeai as genai
from langchain.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv

# Load env variables (make sure to have a .env file with GOOGLE_API_KEY)
load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

def extract_text_from_pdfs(pdf_files):
    """Iterates through uploaded PDFs and extracts all text into a single string."""
    combined_text = ""
    for pdf in pdf_files:
        # Initialize the PDF reader for each file
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            combined_text += page.extract_text()
    return combined_text

def split_text_into_chunks(text):
    """Splits the massive text block into manageable chunks for the vector store."""
    # Using a 10k chunk size with a 1k overlap so we don't cut off context mid-sentence
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=1000)
    return text_splitter.split_text(text)

def create_and_save_vector_store(text_chunks):
    """Embeds the text chunks and saves them locally using FAISS."""
    # Using Google's specific embedding model
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
    # Save the index locally so we can query it later
    vector_store.save_local("faiss_index")

def setup_conversational_chain():
    """Sets up the QA chain with a custom prompt tailored for our PDF bot."""
    custom_prompt_template = """
    You are a helpful AI assistant. Answer the user's question as thoroughly as possible based ONLY on the provided context. 
    If the answer is not contained within the provided context, please reply with: "I'm sorry, but that information is not available in the uploaded documents."
    Do not guess or make up an answer.

    Context:
    {context}

    Question: 
    {question}

    Detailed Answer:
    """
    
    # Initialize Gemini Pro with a low temperature for more factual, less creative responses
    llm = ChatGoogleGenerativeAI(model="gemini-pro", temperature=0.2)
    
    prompt = PromptTemplate(template=custom_prompt_template, input_variables=["context", "question"])
    qa_chain = load_qa_chain(llm, chain_type="stuff", prompt=prompt)
    
    return qa_chain

def handle_user_query(user_query):
    """Processes the user's question, searches the DB, and generates a response."""
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    
    # Load our previously saved FAISS index
    # Note: allow_dangerous_deserialization is often needed in newer FAISS versions, but keeping it standard here.
    vector_db = FAISS.load_local("faiss_index", embeddings)
    
    # Find the most relevant chunks of text
    relevant_docs = vector_db.similarity_search(user_query)
    
    # Get the QA chain and run it
    chain = setup_conversational_chain()
    response = chain(
        {"input_documents": relevant_docs, "question": user_query}, 
        return_only_outputs=True
    )

    # Display the result to the user
    st.write("🤖 **AI Response:** ", response["output_text"])

def main():
    st.set_page_config(page_title="PDF Chat AI", page_icon="📚")
    st.title("📚 Chat with Multiple PDFs using Gemini Pro")
    st.markdown("Upload your documents in the sidebar and ask questions right here!")

    user_query = st.text_input("What would you like to know from your documents?")

    if user_query:
        handle_user_query(user_query)

    with st.sidebar:
        st.header("⚙️ Configuration")
        uploaded_pdfs = st.file_uploader("Upload PDF files here", accept_multiple_files=True, type=["pdf"])
        
        if st.button("Process Documents"):
            if not uploaded_pdfs:
                st.warning("Please upload at least one PDF first!")
            else:
                with st.spinner("Extracting and processing text..."):
                    raw_text = extract_text_from_pdfs(uploaded_pdfs)
                    text_chunks = split_text_into_chunks(raw_text)
                    create_and_save_vector_store(text_chunks)
                    st.success("Documents processed successfully! You can now ask questions.")

if __name__ == "__main__":
    main()