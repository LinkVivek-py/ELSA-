import logging
import sys
from pathlib import Path
current_dir = Path(__file__).resolve().parent
root_dir = current_dir.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from llm.logging_config import setup_logging
setup_logging()  # Must be called before any other imports that log

logger = logging.getLogger(__name__)

from llm.brain.runtime import BrainChatInput, get_brain_runtime

def main():
    runtime = get_brain_runtime(start=True)
    logger.info("Sunday Agent Initialized. Type 'quit' to exit.")
    try:
        while True:
            user_input = input("You: ")
            if user_input.lower() in ["quit", "exit"]:
                break

            logger.debug("Processing user input...")
            result = runtime.chat(
                BrainChatInput(
                    message=user_input,
                    username="chinmay",
                    thread_id="default",
                    user_id="7173566704",
                    platform="cli",
                )
            )
            if result.response:
                print(f"Sunday: {result.response}")
    finally:
        runtime.stop()

if __name__ == "__main__":
    main()
