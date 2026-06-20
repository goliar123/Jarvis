from typing import TypedDict, Annotated, Sequence
import operator
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, END

# Define the state for our agent memory
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]

class AgentBrain:
    def __init__(self, model_name="phi3"):
        print(f"Initializing Agent Brain (LangGraph) with model: {model_name}...")
        
        # We assume Ollama is running locally on port 11434
        self.llm = ChatOllama(model=model_name, temperature=0.3)
        self.graph = self._build_graph()
        
        # Short-term memory (conversation history) for this session
        self.memory = []

    def _build_graph(self):
        # Initialize graph
        workflow = StateGraph(AgentState)
        
        # Define the nodes
        workflow.add_node("agent", self._run_agent)
        
        # Define edges
        workflow.set_entry_point("agent")
        workflow.add_edge("agent", END)
        
        # Compile graph
        return workflow.compile()

    def _run_agent(self, state: AgentState):
        messages = state['messages']
        system_msg = SystemMessage(content="You are a highly precise and efficient AI desktop agent. Answer directly and concisely. Do not use conversational filler, greetings, pleasantries, or fluff. Provide only the factual information requested. Keep responses as short as possible.")
        full_messages = [system_msg] + list(messages)
        print("[Brain] Processing with LLM...")
        try:
            response = self.llm.invoke(full_messages)
            return {"messages": [response]}
        except Exception as e:
            error_msg = f"Error connecting to Ollama: {e}. Is Ollama installed and the model '{self.llm.model}' pulled?"
            print(error_msg)
            return {"messages": [AIMessage(content=error_msg)]}

    def process_input(self, user_text: str) -> str:
        # Append to our local session memory
        self.memory.append(HumanMessage(content=user_text))
        
        initial_state = {"messages": self.memory}
        
        final_state = self.graph.invoke(initial_state)
        
        ai_response = final_state['messages'][-1]
        
        # Save AI response to memory
        self.memory.append(ai_response)
        
        return ai_response.content

    def process_input_stream(self, user_text: str):
        # Append to our local session memory
        self.memory.append(HumanMessage(content=user_text))
        
        system_msg = SystemMessage(content="You are a highly precise and efficient AI desktop agent. Answer directly and concisely. Do not use conversational filler, greetings, pleasantries, or fluff. Provide only the factual information requested. Keep responses as short as possible.")
        full_messages = [system_msg] + self.memory
        
        print("[Brain] Streaming LLM response...", end=" ")
        full_response = ""
        try:
            for chunk in self.llm.stream(full_messages):
                token = chunk.content
                full_response += token
                yield token
        except Exception as e:
            error_msg = f"Error: {e}"
            yield error_msg
            full_response = error_msg
            
        self.memory.append(AIMessage(content=full_response))
