import os
from dotenv import load_dotenv
from typing_extensions import TypedDict
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END

# Load variables from .env into os.environ
load_dotenv()

# Initialize the LLM using the Groq API key from .env
llm = ChatOpenAI(
    model="openai/gpt-oss-120b",
    base_url="https://api.groq.com/openai/v1",
    api_key=os.environ["GROQ_API_KEY"],
)

# 1. Define the State (shared data passed between nodes)
class State(TypedDict):
    name: str
    greeting: str
    ai_response: str

# 2. Define a Node (takes current state, returns fields to update)
def say_hello(state: State) -> dict:
    return {"greeting": f"Hello, {state['name']}!"}

def expand_greeting(state: State) -> dict:
    prompt = f"Take this greeting and add a warm, one-sentence welcome message: {state['greeting']}"
    response = llm.invoke(prompt)
    return {"ai_response": response.text}

# 3. Build and compile the Graph
builder = StateGraph(State)
builder.add_node("say_hello", say_hello)
builder.add_node("expand_greeting", expand_greeting)

builder.add_edge(START, "say_hello")
builder.add_edge("say_hello", "expand_greeting")
builder.add_edge("expand_greeting", END)

graph = builder.compile()

# 4. Run it
result = graph.invoke({"name": "Alice", "greeting": "", "ai_response": ""})
print(result)
# Output: {
# 'name': 'Alice', 
# 'greeting': 'Hello, Alice!', 
# 'ai_response': 'It\'s great to see you, Alice!' ||  "Hello, Alice! We're thrilled to have you with us—welcome!" and etc
# }