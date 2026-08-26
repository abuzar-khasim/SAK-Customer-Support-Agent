from state import CustomerSupportState
from tools import retrieve_knowledge
from prompts import RAG_PROMPT
from config import llm

def retrieve_node(state: CustomerSupportState):
    context = retrieve_knowledge.invoke(state["question"])

    return {
        "context": context
    }

def generate_node(state: CustomerSupportState):
    prompt = RAG_PROMPT.invoke(
        {
            "question":state["question"],
            "context": state["context"]
        }
    )
    response = llm.invoke(prompt)

    return {
        "answer": response.content
    }