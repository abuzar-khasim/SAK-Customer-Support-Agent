from dotenv import load_dotenv

import os 
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
load_dotenv()

# paths 
DATA_PATH ="data"
VECTOR_DB_PATH="vectorstore"

# chunks
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 3

#llm

llm  = ChatGroq(model="openai/gpt-oss-120b",
temperature =0,
api_key = os.getenv("GROQ_API_KEY")
)

# embeddings

embeddings = HuggingFaceEmbeddings(
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
)

