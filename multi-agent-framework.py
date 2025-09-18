from crewai import Agent, Task, Crew, Process
from langchain_ollama import OllamaLLM

# === Setup local Ollama LLM ===
coder_llm = OllamaLLM(model="codellama")  # or "llama3", "mistral", etc.
llm_review = OllamaLLM(model="ollama/openhermes:v2.5")
llm_deploy = OllamaLLM(model="ollama/tinyllama")

# === Define LLMs ===
llm_spec = OllamaLLM(model="ollama/mistral")
llm_code = OllamaLLM(model="ollama/codellama:13b")
llm_test = OllamaLLM(model="ollama/deepseek-coder:6.7b")

# === Define Agents ===
planner = Agent(
    role="Planner",
    goal="Break down software requests into subtasks",
    backstory="You are an expert software architect who decomposes problems into implementable steps.",
    llm=llm_spec,
    verbose=True,
)

coder = Agent(
    role="Coder",
    goal="Implement correct Python code for each subtask",
    backstory="You are a senior Python developer. You write clean, tested code with type hints and docstrings.",
    llm=llm_code,
    verbose=True,
)

tester = Agent(
    role="Tester",
    goal="Generate unit tests and run them against the code",
    backstory="You are a meticulous QA engineer. You write pytest/unittest tests and ensure correctness.",
    llm=llm_test,
    verbose=True,
)

reviewer = Agent(
    role="Reviewer",
    goal="Review test results and suggest fixes or confirm success",
    backstory="You are a code reviewer who ensures correctness, style, and robustness.",
    llm=llm_review,
    verbose=True,
)

# === Define Tasks ===
plan_task = Task(
    description="Analyze the user request and break it into subtasks.",
    expected_output="A JSON list of subtasks with names and descriptions.",
    agent=planner,
)

code_task = Task(
    description="Write Python code for each subtask provided by the planner.",
    expected_output="Python functions saved in `.py` modules, no print statements.",
    agent=coder,
)

test_task = Task(
    description="Write Python unit tests for the generated code and report results.",
    expected_output="Test cases in unittest/pytest format with pass/fail summary.",
    agent=tester,
)

review_task = Task(
    description="Check test results. If tests fail, propose fixes. If they pass, declare success.",
    expected_output="Either a fix suggestion for coder or confirmation of success.",
    agent=reviewer,
)

# === Assemble Crew ===
crew = Crew(
    agents=[planner, coder, tester, reviewer],
    tasks=[plan_task, code_task, test_task, review_task],
    process=Process.sequential,  # could also be Process.hierarchical
    verbose=True,
)

# === Run Orchestration ===
if __name__ == "__main__":
    user_request = "Implement a fibonacci(n) function that handles invalid inputs gracefully."
    result = crew.kickoff(inputs={"request": user_request})
    print("\n=== FINAL RESULT ===\n")
    print(result)
