"""
LangGraph Agent with OpenRouter
Uses Grok-4-Fast as main agent and Gemini-Flash-Light as validator
"""

import os
from typing import TypedDict, Annotated, Sequence
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()


# Define the agent state
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    validated_tools: list


# Define 4 simple tools
@tool
def calculate_sum(a: float, b: float) -> float:
    """Calculate the sum of two numbers."""
    return a + b


@tool
def calculate_product(a: float, b: float) -> float:
    """Calculate the product of two numbers."""
    return a * b


@tool
def get_current_weather(location: str) -> str:
    """Get the current weather for a location."""
    # Mock weather data
    return f"The weather in {location} is sunny with a temperature of 72°F"


@tool
def search_web(query: str) -> str:
    """Search the web for information."""
    # Mock search results
    return f"Here are the search results for '{query}': [Mock result 1, Mock result 2]"


# Available tools
ALL_TOOLS = [calculate_sum, calculate_product, get_current_weather, search_web]


def create_llm(modelId: str):
    model = ChatOpenAI(
        model=modelId,
        api_key=os.getenv("API_KEY"),
        base_url="https://openrouter.ai/api/v1",
        temperature=0.7,
    )
    return model


# Initialize LLMs
def create_grok_model(tools=None):
    """Create Grok model via OpenRouter"""
    model = create_llm("x-ai/grok-4-fast")

    if tools:
        model = model.bind_tools(tools)
    return model


def create_validator_model():
    """Create Gemini Flash model for validation"""
    return create_llm("google/gemini-2.5-flash-lite")


# Validation function
def validate_tools_for_query(messages: list, tools: list) -> list:
    """Use Gemini Flash to determine which tools are relevant for the query"""
    validator = create_validator_model()

    tool_descriptions = "\n".join(
        [f"- {tool.name}: {tool.description}" for tool in tools]
    )

    # Build conversation history for context
    conversation_history = "\n".join(
        [
            f"{msg.__class__.__name__}: {msg.content}"
            for msg in messages
            if hasattr(msg, "content") and msg.content
        ]
    )

    validation_prompt = f"""Given the conversation history:
{conversation_history}

Available tools:
{tool_descriptions}

Determine which tools are relevant and might be needed to answer the latest query.
Respond with ONLY the tool names, comma-separated, or "NONE" if no tools are needed.
Be selective - only include tools that are actually relevant.

Response:"""

    response = validator.invoke([HumanMessage(content=validation_prompt)])
    result = response.content.strip()

    if result == "NONE":
        return []

    # Parse tool names from response
    selected_names = [name.strip() for name in result.split(",")]
    validated_tools = [t for t in tools if t.name in selected_names]

    return validated_tools


# Node functions
def validate_and_prepare(state: AgentState) -> AgentState:
    """Validate tools based on the user query and conversation history"""
    messages = state["messages"]

    # Use validator with full message history to determine relevant tools
    validated_tools = validate_tools_for_query(messages, ALL_TOOLS)

    print(f"\n🔍 Validator selected tools: {[t.name for t in validated_tools]}")

    return {"validated_tools": validated_tools, "messages": messages}


def agent_node(state: AgentState) -> AgentState:
    """Main agent node using Grok"""
    validated_tools = state.get("validated_tools", [])

    # Create Grok model with validated tools
    model = create_grok_model(validated_tools)

    # Add system prompt
    system_message = HumanMessage(
        content="""You are a helpful AI assistant. 
You have access to specific tools based on the user's needs. 
Use the available tools when appropriate to provide accurate answers.
If you don't have the right tools, explain what you can and cannot do."""
    )

    messages = [system_message] + state["messages"]
    response = model.invoke(messages)

    return {"messages": [response]}


def should_continue(state: AgentState) -> str:
    """Determine if we should continue or end"""
    messages = state["messages"]
    last_message = messages[-1]

    # If there are tool calls, continue to tools
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"

    # Otherwise end
    return "end"


# Build the graph
def create_agent():
    """Create the LangGraph agent"""
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("validate", validate_and_prepare)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", ToolNode(ALL_TOOLS))

    # Add edges
    workflow.set_entry_point("validate")
    workflow.add_edge("validate", "agent")
    workflow.add_conditional_edges(
        "agent", should_continue, {"tools": "tools", "end": END}
    )
    workflow.add_edge("tools", "agent")

    return workflow.compile()


# Main execution
def main():
    """Run the agent with example queries"""
    agent = create_agent()

    # Preserve message history across turns
    message_history = []

    while True:
        query = input("User: ")

        # Add new user message to history
        message_history.append(HumanMessage(content=query))

        state: AgentState = {
            "messages": message_history.copy(),
            "validated_tools": [],
        }

        result = agent.invoke(state)

        # Update message history with all new messages from the agent
        message_history = list(result["messages"])

        # Print final response
        final_message = result["messages"][-1]
        print(f"\n✅ Response: {final_message.content}")


if __name__ == "__main__":
    # Installation instructions
    print(
        """
    📦 Installation required:
    pip install langgraph langchain langchain-openai langchain-core

    🔑 Set your OpenRouter API key:
    export OPENROUTER_API_KEY='your-key-here'
    """
    )

    main()
