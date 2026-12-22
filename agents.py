from typing import Annotated, TypedDict, Sequence
from langchain_core.messages import BaseMessage, SystemMessage  # Removed unused HumanMessage import
from langgraph.graph import StateGraph, START  # Removed unused END import
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI

from tools import pdf_retrieval_tool


# Define Agent State
class AgentState(TypedDict):
    # Sequence[BaseMessage] - List of Values (it will only hold user message or assistant response)
    # Annotated - Applies a reducer to the List -  Sequence[BaseMessage]
    # add_messages - It is reducer applied to the List - Sequence[BaseMessage] - ensures that new elements can be added to the list

    messages: Annotated[Sequence[BaseMessage], add_messages]


def get_llm(provider: str, api_key: str):
    """Instantiate the appropriate multimodal LLM."""
    if provider == "Google Gemini":
        return ChatGoogleGenerativeAI(
            model="gemini-3.6-flash", 
            google_api_key=api_key,
            temperature=0.2
        )
    elif provider == "OpenAI":
        return ChatOpenAI(
            model="gpt-4o", 
            api_key=api_key,
            temperature=0.2
        )   
    else:
        raise ValueError("Unsupported LLM Provider.")


def create_multimodal_rag_graph(provider: str, api_key: str):
    """Builds and compiles the LangGraph state graph."""
    
    # 1. Initialize Model & Tools
    tools = [pdf_retrieval_tool]
    llm = get_llm(provider, api_key)
    llm_with_tools = llm.bind_tools(tools)

    # 2. Define Node Execution
    def agent_node(state: AgentState):
        system_prompt = SystemMessage(content=(
            "You are an expert multimodal document assistant capable of analyzing text, "
            "tables, graphs, and images inside PDFs. "
            "Always use the `pdf_retrieval_tool` to search for answers when user queries relate "
            "to uploaded files. Analyze retrieved text, table data, and image descriptions carefully."
        ))
        
        messages = [system_prompt] + list(state["messages"])
        response = llm_with_tools.invoke(messages)

        # Return full AIMessage for both OpenAI and Gemini so tool calling works
        return {"messages": [response]}

    # 3. Construct Graph
    workflow = StateGraph(AgentState)

    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", ToolNode(tools))                

    # 4. Set Edges
    workflow.add_edge(START, "agent")          
    workflow.add_conditional_edges("agent", tools_condition)
    workflow.add_edge("tools", "agent")

    return workflow.compile()