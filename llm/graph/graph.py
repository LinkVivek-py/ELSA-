import logging
import os

from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode, tools_condition
from llm.graph.states.state import ChatState
from llm.graph.nodes.agent import agent_node
from llm.graph.nodes.context import context_gathering_node
from llm.graph.nodes.memory_processor import memory_processing_node
from llm.graph.nodes.action_analyzer import action_analyzer_node
from llm.graph.tools.manager import get_all_tools
from llm.graph.postgres_saver import PostgresSaver
from llm.graph.sqlite_saver import SQLiteSaver

logger = logging.getLogger(__name__)


def _default_checkpointer():
    backend = os.getenv("CHECKPOINTER_BACKEND", "auto").strip().lower()
    sqlite_path = os.getenv("CHECKPOINTER_SQLITE_PATH")

    if backend == "sqlite":
        logger.info("Using SQLite checkpointer")
        return SQLiteSaver(sqlite_path=sqlite_path)

    if backend == "postgres":
        logger.info("Using Postgres checkpointer")
        return PostgresSaver()

    try:
        logger.info("Trying Postgres checkpointer")
        return PostgresSaver()
    except Exception as exc:
        logger.warning("Postgres checkpointer unavailable, falling back to SQLite: %s", exc)
        return SQLiteSaver(sqlite_path=sqlite_path)

def create_graph(checkpointer=None):
    workflow = StateGraph(ChatState)
    
    # Add nodes
    workflow.add_node("context_gathering", context_gathering_node)
    workflow.add_node("action_analyzer", action_analyzer_node)
    workflow.add_node("agent", agent_node)
    workflow.add_node("memory_processor", memory_processing_node)
    
    tools = get_all_tools()
    tool_node = ToolNode(tools)
    workflow.add_node("tools", tool_node)
    
    # Add edges
    # Start with context gathering to populate memory_context
    workflow.set_entry_point("context_gathering")
    
    # Then analyze actions and go to agent
    workflow.add_edge("context_gathering", "action_analyzer")
    workflow.add_edge("action_analyzer", "agent")
    
    workflow.add_conditional_edges(
        "agent",
        tools_condition,
        {
            "tools": "tools",
            END: "memory_processor"
        }
    )
    
    workflow.add_edge("tools", "agent")
    workflow.add_edge("memory_processor", END)
    
    if checkpointer is None:
        checkpointer = _default_checkpointer()
    return workflow.compile(checkpointer=checkpointer)
