"""Offline suite, including standalone test functions and unittest classes."""
import importlib
import inspect
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


def block_network(event, args):
    # Windows asyncio implements socketpair using a loopback connection.
    if event == "socket.connect" and args[1][0] in ("127.0.0.1", "::1"):
        return
    if event in {"socket.connect", "socket.sendto", "socket.getaddrinfo"}:
        raise RuntimeError("Offline suite cannot make network requests")


def main():
    if not __debug__:
        raise RuntimeError("Re-run without -O so that Python assertions are enabled")
    sys.addaudithook(block_network)
    with TemporaryDirectory() as directory:
        os.environ.update(PYTHON_DOTENV_DISABLED="1", RAG_RUN_LIVE_TESTS="0",
                          ZHIPU_API_KEY="", ZHIPU_CHAT_MODEL="", RAG_MAX_DISTANCE="0.65",
                          RAG_DATA_DIR=directory, RAG_RERANK_MODEL_DIR=str(Path(directory)/"models"),
                          ANONYMIZED_TELEMETRY="FALSE", HF_HUB_OFFLINE="1")
        suite = unittest.TestSuite()
        with patch("zai.ZhipuAiClient", side_effect=AssertionError("Offline tests cannot call the SDK")):
            for path in sorted(Path(__file__).parent.glob("test_*.py")):
                module = importlib.import_module("tests." + path.stem)
                suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(module))
                for name, func in inspect.getmembers(module, inspect.isfunction):
                    if name.startswith("test_") and func.__module__ == module.__name__:
                        suite.addTest(unittest.FunctionTestCase(func))
            result = unittest.TextTestRunner().run(suite)
        return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
