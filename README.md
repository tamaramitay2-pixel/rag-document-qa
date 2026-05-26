# PDF RAG Query Engine 📄🔍

A Retrieval-Augmented Generation (RAG) pipeline built with `llama_index` and OpenAI. This project ingests local PDF documents, processes them into vector embeddings, and allows users to query the document content using natural language. 

## The Concept
Standard LLMs often hallucinate or lack domain-specific knowledge. By implementing a RAG architecture, this tool grounds the LLM's responses strictly in the provided local documents. If the answer isn't in the text, the model will clearly state that the information is missing, ensuring high reliability.

## Features
* **Document Ingestion:** Automatically loads and parses PDF files from a local directory.
* **Smart Chunking:** Uses `SentenceSplitter` to break down documents into manageable overlapping chunks (500 tokens, 50 overlap) for optimal context retrieval.
* **Vector Search:** Converts text chunks into embeddings using OpenAI's `text-embedding-3-small` and indexes them in a local Vector Store.
* **Precision Querying:** Retrieves the top 3 most relevant chunks to synthesize an accurate response based *only* on the provided context.

## Tech Stack
* Python
* LlamaIndex (`llama_index.core`)
* OpenAI API (`gpt-4o-mini`, `text-embedding-3-small`)

## Setup & Installation

1. Clone the repository:
   ```bash
   git clone [https://github.com/ylzn567/your-repo-name.git](https://github.com/ylzn567/your-repo-name.git)
   cd your-repo-name
