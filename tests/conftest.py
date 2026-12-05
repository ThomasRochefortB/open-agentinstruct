"""Avoid loading local dotenv credentials during tests."""
import os

os.environ["PYTHON_DOTENV_DISABLED"] = "1"
