from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from config import (DATA_PATH,VECTOR_DB_PATH,CHUNK_SIZE,CHUNK_OVERLAP,embeddings)

# loading documents
loader  = PyPDFDirectoryLoader(DATA_PATH)

documents = loader.load()


# splitting docs
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP
)

chunks = text_splitter.split_documents(documents)

# create vector store

vectorstore = FAISS.from_documents(
    documents=chunks,
    embedding=embeddings
)

vectorstore.save_local(VECTOR_DB_PATH)
print(f"Documents Loaded: {len(documents)}")
print(f"Chunks Created: {len(chunks)}")
#print("vectorstore creatd")