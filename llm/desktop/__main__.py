import logging
import time

from llm.brain.runtime import get_brain_runtime
from llm.logging_config import setup_logging

setup_logging()
logger = logging.getLogger(__name__)


def main():
    runtime = get_brain_runtime(start=True)
    runtime.start_desktop_daemon(force=True)
    logger.info("Sunday desktop daemon running. Press Ctrl+C to stop.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        runtime.stop()


if __name__ == "__main__":
    main()
