# Multi-Agent LangChain System

## Overview

This project implements a **multi-agent system** using LangChain and the Groq LLM API. The system dynamically routes user input to different agents based on **intent detection** (factual vs. creative) and maintains a conversation memory.

It includes:

* **Factual Agent**: Handles factual questions.
* **Creative Agent**: Handles creative prompts like stories, poems, or ideas.
* **Intent Detection Agent**: Determines if the input is factual or creative.
* **Memory**: ConversationBufferMemory stores chat history.

---

## LLM / Tooling Used

* **Groq LLM** (`openai/gpt-oss-20b`): Used for all three agents (factual, creative, intent detection).

  * `llm_factual`: Temperature = 0 → deterministic answers.
  * `llm_creative`: Temperature = 0.7 → more creative outputs.
  * `llm_intent`: Temperature = 0 → deterministic classification of input.
* **LangChain**: For building LLM chains, prompts, tools, and memory management.
* **LangChain Agents**: Custom multi-agent orchestration using `Tool` objects and memory.

---

## Prompt Design

### 1. Intent Detection Prompt

```text
You are an intent detection agent.
Decide if the user's input is a factual question or a creative prompt.

User Input: {user_input}

If factual, respond with 'Factual'.
If creative, respond with 'Creative'.
```

* Classifies user input into **Factual** or **Creative**.
* The output guides which agent will handle the query.

### 2. Factual Agent Prompt

```text
You are a helpful assistant that answers factual questions accurately and concisely.

Question: {query}

Answer:
```

* Designed to provide **concise, accurate answers** to questions like "Who wrote Hamlet?" or "What is the capital of France?"

### 3. Creative Agent Prompt

```text
You are a creative assistant. Generate a story, poem, idea, or imaginative output based on the prompt:

Prompt: {prompt}

Creative Output:
```

* Encourages **imaginative responses** like stories, poems, or ideas.
* Higher temperature setting in the LLM promotes creativity.

---

## Intent Detection and Agent Switching

1. **Input Processing**

   * When a user provides input, it first goes through the **Intent Detection Agent** (`intent_chain`) which classifies it as `Factual` or `Creative`.

2. **Routing**

   * If the intent is **factual**, the input is passed to the **Factual Agent**.
   * If the intent is **creative**, the input is passed to the **Creative Agent**.

3. **Memory Integration**

   * The system saves both the user input and agent response to **ConversationBufferMemory**.
   * Memory can be used for multi-turn conversations, allowing context-aware responses.

4. **Execution Flow**

```text
User Input -> Intent Detection -> Route to Correct Agent -> Generate Response -> Save in Memory -> Return Response
```

---

## Running the System

1. Install dependencies:

```bash
pip install langchain groq python-dotenv
```

2. Create a `.env` file with your Groq API key:

```
GROQ_API_KEY=your_groq_api_key_here
```

3. Run the agent system:

```bash
python agent.py
```

4. Chat with the system. Type `quit` to exit.

---

## Notes

* **Temperature Settings**: Factual agent is deterministic, creative agent is stochastic.
* **Dynamic Routing**: New tools/agents can easily be added by updating the `tools` list.


