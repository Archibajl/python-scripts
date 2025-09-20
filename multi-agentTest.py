import pytest
from multi-agent-framework import run_command

class DummyResponse:
    """Fake response object to simulate Crew output."""
    def __str__(self):
        return "Dummy orchestrator response"

def test_run_command_monkeypatch(monkeypatch):
    """
    Unit test that run_command works with mocked Crew.kickoff.
    Prevents calling a real Ollama instance.
    """

    # Patch Crew.kickoff to return DummyResponse
    monkeypatch.setattr("llm_cluster_shell.Crew.kickoff", lambda self, inputs: DummyResponse())

    result = run_command("Write a hello world function in Python")

    # Ensure the mocked response is returned
    assert isinstance(result, DummyResponse)
    assert "Dummy orchestrator response" in str(result)

def test_run_command_structure(monkeypatch):
    """
    Verify that run_command constructs tasks and agents correctly.
    """
    called_inputs = {}

    def fake_kickoff(self, inputs):
        called_inputs.update(inputs)
        return "ok"

    monkeypatch.setattr("llm_cluster_shell.Crew.kickoff", fake_kickoff)

    run_command("reverse a string")

    # Ensure the request was passed through to Crew
    assert called_inputs.get("request") == "reverse a string"
