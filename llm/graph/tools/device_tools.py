from langchain_core.tools import tool

from llm.brain.runtime import get_brain_runtime


@tool
def list_local_apps() -> str:
    """List the known local app aliases Sunday can open on this machine."""
    aliases = get_brain_runtime().action_executor.list_known_apps()
    lines = [f"- {name}: {', '.join(commands)}" for name, commands in sorted(aliases.items())]
    return "\n".join(lines) if lines else "No app aliases configured."


@tool
def open_local_app(app_name: str, arguments: str = "", background: bool = True) -> str:
    """Open an application on the local machine. Use for browser, terminal, files, code, music, or known app aliases."""
    result = get_brain_runtime().action_executor.open_app(app_name, arguments=arguments, background=background)
    return result.detail if result.ok else f"Failed: {result.detail}"


@tool
def open_local_url(url: str) -> str:
    """Open a URL in the machine's default browser."""
    result = get_brain_runtime().action_executor.open_url(url)
    return result.detail if result.ok else f"Failed: {result.detail}"


@tool
def run_local_command(command: str, arguments: str = "", background: bool = True) -> str:
    """Run an allowed local command on the host machine. Use only for direct user-approved device actions."""
    result = get_brain_runtime().action_executor.run_command(command, arguments=arguments, background=background)
    return result.detail if result.ok else f"Failed: {result.detail}"
