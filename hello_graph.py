from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END

# 1. Define the State (shared data passed between nodes)
class State(TypedDict):
    name: str
    greeting: str

# 2. Define a Node (takes current state, returns fields to update)
def say_hello(state: State) -> dict:
    return {"greeting": f"Hello, {state['name']}!"}

# 3. Build and compile the Graph
builder = StateGraph(State)
builder.add_node("say_hello", say_hello)
builder.add_edge(START, "say_hello")
builder.add_edge("say_hello", END)

graph = builder.compile()

# 4. Run it
result = graph.invoke({"name": "Alice", "greeting": ""})
print(result)
# Output: {'name': 'Alice', 'greeting': 'Hello, Alice!'}