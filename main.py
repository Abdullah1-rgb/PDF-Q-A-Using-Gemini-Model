import streamlit as st
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Setup Page Config
st.set_page_config(page_title="PDF QA with Gemini", layout="wide")

st.title("📘 Gemini PDF Question Answering")
st.markdown("---")

# 1. Initialize Session State
# We use this to store the vector_store so we don't have to re-process 
# the PDF every time you type a new question.
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

# Sidebar for API Key and File Upload
with st.sidebar:
    st.header("Configuration")
    
    # Optional: Allow user to input key manually if not in .env
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        api_key = st.text_input("Enter Gemini API Key", type="password")
    
    if api_key:
        os.environ["GOOGLE_API_KEY"] = api_key
    
    uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])
    
    process_button = st.button("Process PDF")

# 2. Process the PDF only when button is clicked
if process_button and uploaded_file and api_key:
    with st.spinner("Processing PDF... This might take a moment."):
        try:
            # Save file temporarily
            pdf_path = "temp_uploaded.pdf"
            with open(pdf_path, "wb") as f:
                f.write(uploaded_file.read())

            # Load PDF
            loader = PyPDFLoader(pdf_path)
            docs = loader.load()

            # Split Text
            # Increased overlap ensures context isn't cut off in the middle of a sentence
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200,
                separators=["\n\n", "\n", ".", " ", ""]
            )
            chunks = splitter.split_documents(docs)

            # Create Embeddings
            # Switch to HuggingFace embeddings (runs locally)
            embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
            
            # Create Vector Store
            st.session_state.vector_store = FAISS.from_documents(chunks, embeddings)
            
            st.success(f"PDF processed! Created {len(chunks)} text chunks.")
            
        except Exception as e:
            st.error(f"Error processing PDF: {e}")

# 3. Main QA Interface
if st.session_state.vector_store is not None:
    query = st.text_input("Ask a question specific to your PDF:")

    if query:
        # Retrieve context
        # k=5 fetches the top 5 most relevant chunks
        retriever = st.session_state.vector_store.as_retriever(search_kwargs={"k": 5})
        print("Retrieving context for query:", query)
        results = retriever.invoke(query)
        print(f"resluts: {results}")
        
        # Combine content
        context_text = "\n\n".join([doc.page_content for doc in results])
        
        # Strict Prompt Template
        prompt = f"""
        You are a highly precise document analyst. Your task is to answer the user's question based strictly on the provided PDF context.

        RULES:
        1. Answer ONLY using the information from the 'PDF Context' below.
        2. If the answer is not in the context, strictly state: "I cannot find this specific information in the provided PDF."
        3. Do not use outside knowledge.
        4. Quote specific numbers or sentences if they appear in the text.

        ### PDF Context:
        {context_text}

        ### Question:
        {query}

        ### Answer:
        """

        # Initialize LLM
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash", 
            temperature=0.0 # Keep temperature 0 for factual accuracy
        )

        with st.spinner("Analyzing document..."):
            response = llm.invoke(prompt)
            
            st.markdown("### Answer")
            st.write(response.content)

        # 4. Debugging: Show User the Source
        # This helps you understand WHY the AI gave that answer
        with st.expander("🔎 View Retrieved Source Chunks (Debugging)"):
            for i, doc in enumerate(results):
                st.markdown(f"**Chunk {i+1} (Page {doc.metadata.get('page', 'Unknown')}):**")
                st.info(doc.page_content)

else:
    if not api_key:
        st.warning("Please provide an API Key in the sidebar.")
    elif not uploaded_file:
        st.info("Please upload a PDF document to begin.")