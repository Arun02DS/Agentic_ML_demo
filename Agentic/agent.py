from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
from langchain.memory import ConversationBufferMemory
from langchain.agents import Tool, initialize_agent, AgentType
import os


load_dotenv()

# Access environment variables
GROQ_API_KEY = os.getenv("GROQ_API_KEY")


# Initialize LLM
llm_factual = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0,
        max_tokens=None,
        reasoning_format="parsed",
        api_key = GROQ_API_KEY
    )
llm_creative = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.7,
        max_tokens=None,
        reasoning_format="parsed",
        api_key = GROQ_API_KEY
    ) 
llm_intent = ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0,
        max_tokens=None,
        reasoning_format="parsed",
        api_key = GROQ_API_KEY
    )  


# Memory
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)


# Intent Detection Agent

intent_prompt = PromptTemplate(
    input_variables=["user_input"],
    template="""
You are an intent detection agent.
Decide if the user's input is a factual question or a creative prompt.

User Input: {user_input}

If factual, respond with 'Factual'.
If creative, respond with 'Creative'.
"""
)
intent_chain = LLMChain(llm=llm_intent, prompt=intent_prompt)

def intent_agent(user_input: str) -> str:
    return intent_chain.run(user_input).strip().lower()


# Dynamic Factual Agent
factual_prompt = PromptTemplate(
    input_variables=["query"],
    template="""
You are a helpful assistant that answers factual questions accurately and concisely.

Question: {query}

Answer:
"""
)
factual_chain = LLMChain(llm=llm_factual, prompt=factual_prompt)
def factual_agent(query: str) -> str:
    return factual_chain.run(query)


# Creative Agent
creative_prompt = PromptTemplate(
    input_variables=["prompt"],
    template="""
You are a creative assistant. Generate a story, poem, idea, or imaginative output based on the prompt:

Prompt: {prompt}

Creative Output:
"""
)
creative_chain = LLMChain(llm=llm_creative, prompt=creative_prompt)
def creative_agent(prompt: str) -> str:
    return creative_chain.run(prompt)


# Tools for Agent
tools = [
    Tool(
        name="FactualAgent",
        func=factual_agent,
        description="Answers factual questions like 'who', 'what', 'where', 'when'."
    ),
    Tool(
        name="CreativeAgent",
        func=creative_agent,
        description="Generates creative content such as stories, poems, ideas, etc."
    )
]

# Multi-Agent System
class MultiAgentSystem:
    def __init__(self):
        self.memory = memory
        self.tools = {tool.name: tool for tool in tools}

    def process_input(self, user_input: str) -> str:
        # Step 1: Detect intent
        intent = intent_agent(user_input)
        
        # Step 2: Route to the correct tool
        if "factual" in intent:
            response = self.tools["FactualAgent"].run(user_input)
        else:
            response = self.tools["CreativeAgent"].run(user_input)
        
        # Step 3: Save in memory
        self.memory.save_context({"input": user_input}, {"output": response})
        return response


if __name__ == "__main__":
    agent_system = MultiAgentSystem()
    print("Fully Agentic LangChain System Ready! Type 'quit' to exit.\n")

    while True:
        user_input = input("You: ")
        if user_input.lower() == "quit":
            break
        reply = agent_system.process_input(user_input)
        print("Agent:", reply)
