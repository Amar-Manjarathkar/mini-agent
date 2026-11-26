# Mini-Agent project notes

The mini-agent is a local tool-calling agent written in Python without any
agent framework. It talks to a local llama-server that serves Qwen3 1.7B.

The agent loop has hard execution limits: at most six LLM steps, eight tool
calls in total, four tool calls per step, and two repeats of the same call.
Every tool call passes through a validation boundary that rejects unknown
tools, invalid JSON, missing arguments and wrong types.

Tools available to the model: calculator, read_file, write_file, csv_summary,
current_datetime, date_add, remember, recall and search_docs.

Conversations are stored as one JSON file per session under the sessions
folder. Long-term memory is a flat list of facts in memory/memory.json, and
the newest facts are injected into the system prompt on every run.

The embedding server for search_docs runs separately from the chat server and
listens on port 8081. The index is stored in index/docs.json.
