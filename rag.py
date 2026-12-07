
from dotenv import load_dotenv
load_dotenv()

# import all packages
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI

"""
GoogleGenerativeAIEmbeddings = Create embeddings
ChatGoogleGenerativeAI = Generate question and answer
"""

from langchain_community.vectorstores import InMemoryVectorStore

# document loading
loader = PyPDFLoader("C:/Users/Hp/Desktop/RAG Project/medical_report.pdf")

docs = loader.load()

# splitting
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

docs = splitter.split_documents(docs)

# embedding
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2-preview"
)

# vectors stored
vector_db = InMemoryVectorStore.from_documents(
    documents=docs,
    embedding=embeddings
)

# user query
query = "What is the name of patient?"

# find most relevant chunks in vector db
documents = vector_db.similarity_search(
    query=query,
    k=2
)

# create context
context = ""

for doc in documents:
    context = context + doc.page_content + "\n\n"

# prompt
prompt = f"""You are a document question-answering assistant.

Answer the question using only the provided context.

Instructions:
- Return only the exact answer extracted from the document.
- Preserve the original name format and capitalization.
- Do not provide explanations.
- Do not provide additional patient details.
- Do not make up any information.
- If the answer is not available in the context, return "Answer not found".

Context:
{context}

Question: {query}

Answer:"""

# LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-4-hydrogen"
)

# generate answer
answer = llm.invoke(prompt)

print(answer.content)
