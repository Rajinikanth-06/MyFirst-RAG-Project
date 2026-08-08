import streamlit as st
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

# Explicitly load .env
load_dotenv(".env", override=True)

# Check whether API key exists
api_key = os.getenv("GROQ_API_KEY")

st.title("Groq LLM Web App")

question = st.text_input("Ask your question")

if question:
    if not api_key:
        st.error("GROQ_API_KEY was not loaded from .env")
    else:
        llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            api_key=api_key
        )

        response = llm.invoke(question)

        st.write(response.content)