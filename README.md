# RAG-SklearnDoc

A Retrieval-Augmented Generation (RAG) chatbot built to answer questions about the latest [Scikit-learn (sklearn)](https://scikit-learn.org/stable/) documentation using local LLMs (via Ollama), embeddings, and context-aware querying. Designed for developers who want fast, offline-friendly access to ML docs.

---

## Requirements

Before running this project, make sure the following components are installed and configured:

### 1. Ollama

Install [Ollama](https://ollama.com/download) (for local LLMs).

Then pull the required models:

```bash
ollama pull llama3.1:8b
ollama pull llama3.2:3b
ollama pull nomic-text-embed
```


### 2. Docker
Install [Docker](https://www.docker.com/products/docker-desktop/) necessary for running a Weaviate vector database for document embeddings.

Then run the following line in the terminal:
```bash
docker-compose up -d
```


### 3. LangChain API key

Sign up at [LangChain](https://www.langchain.com/) and get an API key and add it to .env

### 4. TAvily API key

Get a [Tavily](https://www.tavily.com/) API key necessary for performing web searches aand add it to .env


### 5. Run the application

#### 5.1 Run crawling.ipynb to generate a list of all the available links in the scikit-learn documentation

#### 5.2 Run embedding.py to divide the entire documentation into chunks, embed it into vectors and save it in a vector database

#### 5.3 Start the application by running:
```python
streamlit run streamlit_chatbot.py
```
