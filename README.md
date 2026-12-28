# LangGraph Hello Graph

This example builds a small LangGraph workflow that creates a greeting and asks a chat model to expand it into a warm welcome.

## Workflow

The graph passes a shared `State` dictionary through two nodes:

1. `say_hello` uses the input `name` to set `greeting`.
2. `expand_greeting` sends that greeting to a Groq-hosted Llama model through LangChain's `ChatOpenAI` integration.
3. The graph returns the original name, the greeting, and the model-generated `ai_response`.

`ChatOpenAI.invoke()` returns an `AIMessage`. Its `content` may be a string or a list of content blocks; `response.text` extracts the text as a string for the graph state.

## Requirements

- Python 3.9 or newer
- A Groq API key

Install the packages:

```powershell
python -m pip install langgraph langchain-openai python-dotenv typing_extensions
```

## Configure the API key

Create a `.env` file in the project directory with your Groq key:

```text
GROQ_API_KEY=your_groq_api_key
```

Do not commit `.env` or put API keys in source code. If a key was previously exposed, revoke it and use a newly generated key.

## Run

From the project directory:

```powershell
python hello_graph.py
```

The script prints the final graph state. The generated welcome text can vary between runs.
