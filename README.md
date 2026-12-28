# LangGraph Hello Graph

A minimal Python example that shows how to create and run a LangGraph state graph.

## What the code does

The graph passes a shared `State` dictionary through one node:

1. `State` declares two values: `name` and `greeting`.
2. The `say_hello` node reads `name` and creates a greeting.
3. The graph connects `START` -> `say_hello` -> `END`.
4. The compiled graph receives `{"name": "Alice", "greeting": ""}` and prints the final state.

The expected output is:

```text
{'name': 'Alice', 'greeting': 'Hello, Alice!'}
```

## Prerequisites

- Python 3.9 or newer
- The `langgraph` and `typing_extensions` packages

Install the dependencies:

```powershell
python -m pip install langgraph typing_extensions
```

## Run the example

From the project directory, run:

```powershell
python hello_graph.py
```

## Code overview

### State

```python
class State(TypedDict):
    name: str
    greeting: str
```

`TypedDict` provides type information for the shared data. Each LangGraph node can read this state and return only the fields it wants to update.

### Node

```python
def say_hello(state: State) -> dict:
    return {"greeting": f"Hello, {state['name']}!"}
```

This node reads `state["name"]` and updates `greeting`.

### Graph

```python
builder = StateGraph(State)
builder.add_node("say_hello", say_hello)
builder.add_edge(START, "say_hello")
builder.add_edge("say_hello", END)
```

`StateGraph(State)` creates a graph that uses the `State` structure. `add_node` registers the Python function, while `add_edge` defines the execution order.

```python
graph = builder.compile()
```

Compilation validates and prepares the graph for execution.

### Invocation

```python
result = graph.invoke({"name": "Alice", "greeting": ""})
print(result)
```

`invoke` runs the graph with the initial state and returns the final state after all nodes finish.
