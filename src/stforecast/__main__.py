from .logging_config import setup_logging
from .cli import app

if __name__ == "__main__":
    setup_logging()
    app()
