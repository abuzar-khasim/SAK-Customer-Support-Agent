from langchain_core.tools import tool

from rag import RAG

rag = RAG()

@tool
def retrieve_knowledge(question: str) ->str:
    """
    Retrieve relevant information from the company knowledge base.
    """

    docs = rag.retrieve(question)

    context = "\n\n".join(
        doc.page_content
        for doc in docs
        )
    return context

if __name__ =="__main__":
    while True:
        question = input("Q:")

        if question == "exit":
            break
        print(retrieve_knowledge.invoke(question))

