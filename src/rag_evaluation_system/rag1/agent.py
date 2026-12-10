from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langchain.messages import HumanMessage

from rag_evaluation_system.rag1 import tools as tl
from rag_evaluation_system.rag1.tools import collecting_info
from rag_evaluation_system.rag1.prompts import system_agent_prompt
from rag_evaluation_system.rag1.objects import Answer

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

tools = [collecting_info]

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=system_agent_prompt,
    response_format=Answer
)

def ask(question) -> dict:
    """Answer the user's question about the pdf"""

    tl.last_retrieved_context = []

    result = agent.invoke(
        {"messages" : [HumanMessage(content=question)]}
    )

    structured_response = result["structured_response"]

    return {
        "answer": structured_response.answer,
        "context": structured_response.context
    }

# print(ask("What is the diet of Penguins"))