from typing import TypedDict, Annotated, Sequence
import operator
import os
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END

load_dotenv()

# Define the state for our agent memory
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]

class AgentBrain:
    def __init__(self, mode="cloud"):
        self.mode = mode
        self.memory = []
        
        if self.mode == "cloud":
            print("[Brain] Initializing Cloud Engine (HuggingFace InferenceClient)...")
            try:
                from huggingface_hub import InferenceClient
            except ImportError:
                print("ERROR: Please run 'pip install huggingface-hub python-dotenv'")
                raise
                
            hf_token = os.environ.get("HF_TOKEN")
            if not hf_token:
                print("WARNING: HF_TOKEN not found in .env. Falling back to local mode.")
                self.mode = "local"
            else:
                self.hf_client = InferenceClient(model="Qwen/Qwen2.5-72B-Instruct", token=hf_token)
                self.hf_fallback_client = InferenceClient(model="Qwen/Qwen2.5-32B-Instruct", token=hf_token)
                print("[Brain] Successfully connected to Qwen2.5 Cloud Engine.")
                    
        if self.mode == "local":
            print("[Brain] Initializing Local Engine (Ollama/phi3)...")
            from langchain_ollama import ChatOllama
            self.llm = ChatOllama(model="phi3", temperature=0.1)
        
        self.graph = self._build_graph()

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

    def clear_memory(self):
        """Wipes the short-term conversation memory to reset context."""
        print("[Brain] Memory cleared.")
        self.memory = []

    def summarize_result(self, tool_name, tool_arg, result_text):
        """Summarizes a tool execution result WITHOUT access to tools (prevents recursive tool calls)."""
        # Truncate massive results to prevent context overflow
        if len(result_text) > 2000:
            result_text = result_text[:2000] + "\n... (truncated)"
            
        summary_prompt = f"""You just executed '{tool_name}' on '{tool_arg}' for the user.
Here is the result:
---
{result_text}
---
Briefly summarize this result for the user in 1-3 sentences. Do NOT use any tools or tags. Just speak naturally."""
        
        messages = [{"role": "system", "content": "You are Jarvis, a helpful desktop assistant. Answer naturally. Do NOT output any [TOOL_CALL] or [CLARIFY] tags."},
                    {"role": "user", "content": summary_prompt}]
        
        try:
            if self.mode == "cloud":
                try:
                    streamer = self.hf_client.chat_completion(messages, stream=True, max_tokens=256)
                except Exception:
                    streamer = self.hf_fallback_client.chat_completion(messages, stream=True, max_tokens=256)
                    
                for chunk in streamer:
                    token = chunk.choices[0].delta.content or ""
                    if token:
                        yield token
            else:
                lc_messages = [SystemMessage(content=messages[0]["content"]), HumanMessage(content=messages[1]["content"])]
                for chunk in self.llm.stream(lc_messages):
                    if chunk.content:
                        yield chunk.content
        except Exception as e:
            yield f"Tool completed but summary failed: {e}"

    def process_input_stream(self, user_text: str):
        self.memory.append(HumanMessage(content=user_text))
        
        system_prompt = """You are Jarvis, a helpful desktop AI assistant running on Windows. 
You can execute terminal commands or read/write files for the user if they ask you to.
To use a tool, you MUST output ONLY the tool command. Do not add any conversational text.

Available Tools:
- To run a terminal command (Use Windows CMD commands, e.g., 'dir' instead of 'ls'): [TOOL_CALL] run_command | <command>
- To read a file: [TOOL_CALL] read_file | <path>
- To write a file: [TOOL_CALL] write_file | <path> | <content>

If the user's command is confusing or incomplete, ask them to clarify:
[CLARIFY] I didn't catch that. What should I do?

If no tools are needed, just answer the user normally.

Example 1:
User: What files are in my folder?
Jarvis: [TOOL_CALL] run_command | dir

Example 2:
User: Read script.py
Jarvis: [TOOL_CALL] read_file | script.py"""
        
        system_msg = SystemMessage(content=system_prompt)
        full_messages = [system_msg] + self.memory
        
        full_response = ""
        buffer = ""
        is_first_yield = True
        is_tool = False
        is_clarify = False
        
        try:
            streamer = None
            if self.mode == "cloud":
                messages = []
                for msg in full_messages:
                    if isinstance(msg, SystemMessage): role = "system"
                    elif isinstance(msg, HumanMessage): role = "user"
                    elif isinstance(msg, AIMessage): role = "assistant"
                    else: role = "user"
                    messages.append({"role": role, "content": msg.content})
                    
                try:
                    streamer = self.hf_client.chat_completion(messages, stream=True, max_tokens=1024)
                except Exception as e:
                    print(f"[Brain] 72B failed, falling back to 32B... ({e})")
                    streamer = self.hf_fallback_client.chat_completion(messages, stream=True, max_tokens=1024)
            else:
                streamer = self.llm.stream(full_messages)
                
            for chunk in streamer:
                if self.mode == "cloud":
                    token = chunk.choices[0].delta.content or ""
                    if not token: continue
                else:
                    token = chunk.content
                buffer += token
                full_response += token
                
                if is_first_yield:
                    # Keep buffering until we have enough characters to see what path the LLM is taking
                    if len(buffer) < 20 and not any(kw in buffer for kw in ["[CLARIFY]", "run_command", "read_file", "write_file", "[TOOL_CALL]"]):
                        continue
                        
                    is_first_yield = False
                    
                    if any(kw in buffer for kw in ["run_command |", "read_file |", "write_file |", "[TOOL_CALL]"]):
                        is_tool = True
                    elif "[CLARIFY]" in buffer:
                        is_clarify = True
                        yield buffer
                        buffer = ""
                    else:
                        yield buffer
                        buffer = ""
                else:
                    if is_tool:
                        pass # Silently buffer the entire tool command
                    else:
                        yield token
                
            if is_tool:
                # The LLM finished generating a tool call. Format it perfectly for main.py!
                clean_response = full_response.replace("[TOOL_CALL]", "").strip()
                yield f"[TOOL_CALL] {clean_response}"
                
            if is_clarify:
                self.memory.pop() # remove user's broken command so it doesn't poison memory
            else:
                self.memory.append(AIMessage(content=full_response))
                
        except Exception as e:
            error_msg = f"Error: {e}"
            yield error_msg
