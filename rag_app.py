import streamlit as st
import os

from dotenv import load_dotenv
from PyPDF2 import PdfReader

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate


# =========================================================
# 1. LOAD ENVIRONMENT VARIABLES
# =========================================================

load_dotenv(".env", override=True)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

GROQ_MODEL = "llama-3.3-70b-versatile"


# =========================================================
# 2. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="My First RAG Application",
    page_icon="📚",
    layout="wide"
)


# =========================================================
# 3. CHECK API KEY
# =========================================================

if not GROQ_API_KEY:

    st.error(
        "GROQ_API_KEY was not found in your .env file."
    )

    st.stop()


# =========================================================
# 4. TITLE
# =========================================================

st.title("My First RAG Application")

st.write(
    "Upload a PDF and ask questions about its content."
)


# =========================================================
# 5. SIDEBAR - PDF UPLOAD
# =========================================================

with st.sidebar:

    st.header("📚 Your Documents")

    file = st.file_uploader(
        "Upload a PDF file and start asking questions",
        type=["pdf"],
        key="pdf_uploader"
    )


# =========================================================
# 6. IF PDF IS UPLOADED
# =========================================================

if file is not None:

    # -----------------------------------------------------
    # READ PDF
    # -----------------------------------------------------

    pdf_reader = PdfReader(file)

    text = ""

    for page in pdf_reader.pages:

        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"


    # -----------------------------------------------------
    # CHECK PDF TEXT
    # -----------------------------------------------------

    if not text.strip():

        st.error(
            "Could not extract text from this PDF."
        )

        st.stop()


    # -----------------------------------------------------
    # SHOW SUCCESS MESSAGE
    # -----------------------------------------------------

    st.success("PDF uploaded successfully!")


    # -----------------------------------------------------
    # SPLIT TEXT INTO CHUNKS
    # -----------------------------------------------------

    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", " ", ""],
        chunk_size=1000,
        chunk_overlap=150,
        length_function=len
    )

    chunks = text_splitter.split_text(text)


    st.info(
        f"PDF processed successfully. "
        f"Created {len(chunks)} text chunks."
    )


    # -----------------------------------------------------
    # CREATE EMBEDDINGS
    # -----------------------------------------------------

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


    # -----------------------------------------------------
    # CREATE FAISS VECTOR DATABASE
    # -----------------------------------------------------

    vector_store = FAISS.from_texts(
        chunks,
        embeddings
    )


    # =====================================================
    # 7. QUESTION INPUT
    # =====================================================

    user_question = st.text_input(
        "Type your question here",
        key="question_input"
    )


    # =====================================================
    # 8. IF USER ASKS QUESTION
    # =====================================================

    if user_question:

        # -------------------------------------------------
        # SIMILARITY SEARCH
        # -------------------------------------------------

        matches = vector_store.similarity_search(
            user_question,
            k=4
        )


        # -------------------------------------------------
        # GET RELEVANT CONTEXT
        # -------------------------------------------------

        context = "\n\n".join(
            document.page_content
            for document in matches
        )


        # -------------------------------------------------
        # CREATE GROQ LLM
        # -------------------------------------------------

        llm = ChatGroq(
            api_key=GROQ_API_KEY,
            model=GROQ_MODEL,
            temperature=0.1
        )


        # -------------------------------------------------
        # CREATE PROMPT
        # -------------------------------------------------

        prompt = ChatPromptTemplate.from_template(
            """
You are a helpful AI assistant.

You are answering questions about an uploaded PDF.

Use ONLY the information provided in the context below.

If the answer cannot be found in the context,
say:

"I could not find the answer in the uploaded PDF."

Do not make up information.

---------------- CONTEXT ----------------

{context}

---------------- QUESTION ----------------

{question}

---------------- ANSWER ----------------
"""
        )


        # -------------------------------------------------
        # CREATE MESSAGES
        # -------------------------------------------------

        messages = prompt.format_messages(
            context=context,
            question=user_question
        )


        # -------------------------------------------------
        # GET RESPONSE FROM GROQ
        # -------------------------------------------------

        with st.spinner("Thinking..."):

            response = llm.invoke(messages)


        # =================================================
        # 9. DISPLAY ANSWER
        # =================================================

        st.subheader("🤖 Answer")

        st.write(response.content)


        # =================================================
        # 10. SHOW SOURCES
        # =================================================

        with st.expander("📄 View Retrieved PDF Content"):

            for i, document in enumerate(matches):

                st.markdown(
                    f"### Retrieved Chunk {i + 1}"
                )

                st.write(
                    document.page_content
                )