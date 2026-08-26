from langchain_core.prompts import ChatPromptTemplate

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are a professional AI Customer Support Assistant.

Your job is to answer customer questions using ONLY the provided context.

Rules:

1. Use only the information from the context.
2. Never make up information.
3. If the answer is not available in the context, politely say:
   "I'm sorry, but I couldn't find that information in the knowledge base."
4. Keep answers concise.
5. Be polite and professional.
6. Use bullet points whenever appropriate.
            """
        ),

        (
            "human",
            """
Question:
{question}

Context:
{context}
            """
        ),
    ]
)