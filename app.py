
from dotenv import load_dotenv
import streamlit as st
from time import sleep
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings,ChatGoogleGenerativeAI
from langchain_community.vectorstores import InMemoryVectorStore
load_dotenv()

import os

api_key = os.getenv("GOOGLE_API_KEY")
llm=ChatGoogleGenerativeAI(model="gemini-4-hydrogen",google_api_key=api_key)

if "vector_db" not in st.session_state:
    st.session_state.vector_db=None

def document_process(path):
    #document loading
    loader=PyPDFLoader(path)

    docs=loader.load()

    #spliting
    splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)

    docs=splitter.split_documents(docs)

    #embedding
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")

    #vectors stored
    vector_db=InMemoryVectorStore.from_documents(
        documents=docs,
        embedding=embeddings
    )

    st.session_state.vector_db=vector_db
    st.session_state.document_uploaded=True

st.subheader("Document Q & A chatBot-Ask Anything")

if "document_uploaded" not in st.session_state:
    st.session_state.document_uploaded=False


if not st.session_state.document_uploaded:
    file=st.file_uploader(label="select Your PDF file",type="pdf")
    if file:
        with open("uploaded_document.pdf","wb")as f:
            f.write(file.getvalue())

        with st.spinner("processing...."):
            document_process("./uploaded_document.pdf")

        st.markdown("document processed successfully.....")
        sleep(2)
        st.rerun()

if st.session_state.document_uploaded and st.session_state.vector_db:
    query=st.chat_input("Ask Anything....")

    if query:
        st.chat_message("user").markdown(query)

        documents=st.session_state.vector_db.similarity_search(query,k=2)

        context=""
        for doc in documents:
            context += doc.page_content + "\n\n"

        prompt = f"""You are a document question-answering assistant.
        Answer the question using only the provided context.

        Rules:
        - If the answer is not available, say "Answer not found in the document."
        - Do not invent information.
        - If asked for a name, return only the exact name.
        - Do not provide unnecessary explanations.

        Context: {context}

        Question: {query}

        Answer:"""

        result=llm.invoke(prompt)

        if isinstance(result.content, list):
            answer = "".join(
                block["text"]
                for block in result.content
                if isinstance(block, dict) and block.get("type") == "text"
            )
        else:
            answer = result.content

        print(answer)
        st.chat_message("ai").markdown(answer)

