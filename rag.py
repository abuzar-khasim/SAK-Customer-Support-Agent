from ingest import (VECTOR_DB_PATH,embeddings)
from config import TOP_K
from langchain_community.vectorstores import FAISS

class RAG:
    """
    RAG class responsible for:
    1. Loading the FAISS vector database.
    2. Creating the retriever.
    3. Retrieving relevant documents.
    """
    def __init__(self):
        self.vectorstore = self.load_vectorstore()
        self.retriever = self.create_retriever()

    def load_vectorstore(self):
        """
        Load the FAISS vector database.
        """
        return FAISS.load_local(
            folder_path=VECTOR_DB_PATH,
            embeddings=embeddings,
            allow_dangerous_deserialization=True,
        )

    def create_retriever(self):
        """
        Create a retriever from the vector database.
        """
        return self.vectorstore.as_retriever(
            search_tpye="mmr",
            search_kwargs={
                "k":TOP_K,
                "fetch_k":10
            },
        )

    def retrieve(self, query:str):
        """retrieve relevant docs."""
        return self.retriever.invoke(query)

# debugging

if __name__ == "__main__":
    
    rag = RAG()

    while True:
        query = input("\nAsk a question ('exit' to quit): ")

        if query.lower() == "exit":
            break

        

       # print(f"\n Retrieved {len(docs)} document(s)\n")

        docs = rag.retrieve(query)

        print(f"\n Retrieved {len(docs)} document(s)\n")

        for i, doc in enumerate(docs ,start=1):
            print(f"Document {i}")
            print("-" * 60)
            print(f"Source : {doc.metadata.get('source')}")
            print(f"Page   : {doc.metadata.get('page')}")
            print("\nContent:\n")
            print(doc.page_content)
            print("\n" + "=" * 80)