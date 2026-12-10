from langchain_core.tools import tool
from rag_evaluation_system.rag1.indexing import vector_store

last_retrieved_context = []

@tool
def collecting_info(query: str) -> str:
    """
    Search the PDF knowledge base and return relevant information
    for the user's questions.
    """

    global last_retrieved_context

    docs = vector_store.similarity_search(query, k=2)

    # Save the retrieved chunks for evaluation
    last_retrieved_context = [doc.page_content for doc in docs]

    # Return retrieved information to the LLM
    return "\n\n".join(last_retrieved_context)