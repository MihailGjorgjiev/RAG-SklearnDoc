import logging
from typing import TypedDict, Annotated, List, Dict, Any, Optional
from langchain_core.messages import BaseMessage, AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field
import sqlite3
from datetime import datetime
import weaviate
from weaviate.classes.query import MetadataQuery
from weaviate.classes.data import DataObject
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.tools.tavily_search import TavilySearchResults
from langgraph.graph import StateGraph, END
import gc
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
import weaviate
from langchain_ollama import OllamaEmbeddings, ChatOllama
import logging
from typing import List, Dict, Any, Optional
from weaviate.classes.query import MetadataQuery, Filter
import gc
import asyncio
import concurrent.futures
import threading
from dotenv import load_dotenv
import os

lc_api=load_dotenv("LANGCHAIN_API_KEY")
tv_api=load_dotenv("TAVILY_API_KEY")

os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_TRACING"] = "true"
os.environ["LANGCHAIN_ENDPOINT"] = "https://api.smith.langchain.com"
os.environ["LANGCHAIN_API_KEY"] = lc_api
os.environ["TAVILY_API_KEY"] = tv_api

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BackgroundAsyncRunner:
    """Runs a single persistent asyncio event loop in a background thread.
    Use .submit(coro, timeout) to run a coroutine from synchronous callers.
    """

    def __init__(self):
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._start_loop, daemon=True)
        self._thread.start()

    def _start_loop(self):
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def submit(self, coro, timeout: Optional[float] = None):
        """Submit coroutine to the background loop and wait for the result."""
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result(timeout=timeout)

    def stop(self):
        """Stop the background loop and join the thread (best-effort)."""
        if self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=2)


# Create a global runner instance (import-safe)
_global_async_runner = BackgroundAsyncRunner()


def run_async_safe(coro, timeout=120):
    """Submit a coroutine to the persistent background event loop."""
    return _global_async_runner.submit(coro, timeout=timeout)


class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], "The conversation messages"]
    user_query: str
    keyword: str
    retrieved_docs: List[Dict[str, Any]]
    relevance_scores: List[float]
    web_search_results: List[Dict[str, Any]]
    final_answer: str
    session_id: str
    should_web_search: bool
    retrieval_successful: bool


class RelevanceGrading(BaseModel):
    """Grading model for document relevance"""

    is_relevant: bool = Field(
        description="Whether the document is relevant to the query"
    )
    confidence: float = Field(description="Confidence score between 0 and 1")
    reasoning: str = Field(description="Brief explaination of the relevance decision")


class KeywordExtraction(BaseModel):
    """Extracting keyword for metadata filtering"""

    keyword: str = Field(description="Keyword of the user's query")


class FixedSpelling(BaseModel):
    """Fix any misspellings for vector databse retrieval"""

    sentence: str = Field(description="Fixed spelling of user's query")


class SessionManager:
    """Manager for conversation sessions using SQLite"""

    def __init__(self, db_path: str = "chat_sessions.db"):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """
        )

        cursor.execute(
            """
            CREATE TABLE if not EXISTS messages (
                id INTEGER PRIMARY KEY,
                session_id TEXT,
                role TEXT,
                content TEXT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (session_id) REFERENCES sessions (session_id)
            )
            """
        )

        conn.commit()
        conn.close()

    def create_session(self) -> str:
        session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("INSERT INTO sessions (session_id) VALUES (?)", (session_id,))
        conn.commit()
        conn.close()

        return session_id

    def save_message(self, session_id: str, role: str, content: str):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO messages (session_id, role, content) VALUES (?, ?, ?)",
            (session_id, role, content),
        )
        cursor.execute(
            "UPDATE sessions SET last_updated = CURRENT_TIMESTAMP WHERE session_id = ?",
            (session_id,),
        )
        conn.commit()
        conn.close()

    def get_conversation_history(
        self, session_id: str, limit: int = 10
    ) -> List[BaseMessage]:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute(
            """
            SELECT role, content FROM messages
            WHERE session_id = ?
            ORDER BY timestamp DESC
            LIMIT ?
            """,
            (session_id, limit * 2),
        )

        rows = cursor.fetchall()
        conn.close()

        messages = []
        for role, content in reversed(rows):
            if role == "human":
                messages.append(HumanMessage(content=content))
            elif role == "assistant":
                messages.append(AIMessage(content=content))

        return messages


class WeaviateRetriever:
    """Weaviate Retriever with metadata filtering"""

    def __init__(
        self,
        host: str = "localhost",
        port: int = 8080,
        collection_name: str = "SklearnDocumentation",
    ):
        self.client = None
        self.collection = None
        self.embeddings = None
        self.llm = None
        self.host = host
        self.port = port
        self.collection_name = collection_name
        self._connect()

    def _connect(self):
        try:
            if self.client is None:
                self.client = weaviate.connect_to_local(host=self.host, port=self.port)
                self.collection = self.client.collections.get(self.collection_name)

            if self.embeddings is None:
                self.embeddings = OllamaEmbeddings(
                    model="nomic-embed-text", base_url="http://localhost:11434"
                )

            if self.llm is None:
                self.llm = ChatOllama(
                    model="llama3.2:3b",
                    base_url="http://localhost:11434",
                    temperature=0.1,
                    timeout=1000,
                    keep_alive="5m",
                )
        except Exception as e:
            logger.error(f"Error conecting to services: {e}")
            raise

    def _ensure_connection(self):
        try:
            if self.client is None or self.embeddings is None or self.llm is None:
                self._connect()
        except Exception as e:
            logger.error(f"Failed to ensure connection: {e}")
            raise

    def retrieve_documents(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        self._ensure_connection()
        logger.info(f"Query for Document Retrievel: {query}")
        try:

            extraction_prompt = ChatPromptTemplate.from_template(
                """Extract important class names, function names, 
                or package identifiers from the following query, according to the Sklearn documentation.
                Try to avoid using the works sklearn or scikit-learn and focus on the subject in focus.
                If the subject is more than one word make sure to include all words pertaining to the subject.

                Query:{query} 
                """
            )

            keyword_chain = extraction_prompt | self.llm.with_structured_output(
                KeywordExtraction
            )

            keyword = keyword_chain.invoke({"query": query})
            keyword_pattern = "%" + "%".join(keyword.keyword.split()) + "%"
            logger.info(f"CHATBOT UPDATE: KEYWORD: {keyword.keyword}")
            filters = Filter.any_of(
                [
                    Filter.by_property("title").like(keyword_pattern),
                    Filter.by_property("url").like(keyword_pattern),
                ]
            )

            query_embedding = self.embeddings.embed_query(query)

            response = self.collection.query.near_vector(
                near_vector=query_embedding,
                limit=top_k,
                return_metadata=MetadataQuery(distance=True, score=True),
                filters=filters,
                return_properties=["title", "url", "content"],
            )
            documents = []
            for obj in response.objects:
                doc = {
                    "content": obj.properties.get("content", ""),
                    "title": obj.properties.get("title", ""),
                    "url": obj.properties.get("url", ""),
                    "score": 1 - obj.metadata.distance,
                }
                documents.append(doc)

            logger.info(f"Retrieved {len(documents)} for query: {query[:50]}")
            return documents, keyword.keyword
        except Exception as e:
            logger.error("Error retrieving documents: {e}")

            return [], keyword.keyword

    def close(self):
        try:
            if self.client:
                self.client.close()
                self.client = None
                self.collection = None

            self.embeddings = None

            gc.collect()

        except Exception as e:
            logger.error(f"Error closing Weaviate conection: {e}")


class RAGChatBot:
    """Main RAG Chatbot with LangGraph state management"""

    def __init__(
        self,
        weaviate_host: str = "localhost",
        weaviate_port: int = 8080,
        tavily_api_key: Optional[str] = None,
        ollama_base_url: str = "http://localhost:11434",
    ):

        self.session_manager = SessionManager()
        self.retriever = WeaviateRetriever(weaviate_host, weaviate_port)

        self.llm = ChatOllama(
            model="llama3.1:8b",
            base_url=ollama_base_url,
            temperature=0.1,
            timeout=1000,
            keep_alive="5m",
        )
        self.tiny_llm = ChatOllama(
            model="llama3.2:3b",
            base_url="http://localhost:11434",
            temperature=0.1,
            timeout=1000,
            keep_alive="5m",
        )

        self.web_search = None
        if tavily_api_key:
            self.web_search = TavilySearchResults(
                max_results=3, api_wrapper_key=tavily_api_key
            )

        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        workflow = StateGraph(AgentState)
        workflow.add_node("fix_spelling", self._fix_spelling)
        workflow.add_node("retrieve_documents", self._retrieve_documents)
        workflow.add_node("grade_relevance", self._grade_relevance)
        workflow.add_node("web_search", self._web_search)
        workflow.add_node("generate_answer", self._generate_answer)

        workflow.set_entry_point("fix_spelling")

        workflow.add_edge("fix_spelling", "retrieve_documents")
        workflow.add_edge("retrieve_documents", "grade_relevance")

        workflow.add_conditional_edges(
            "grade_relevance",
            self._decide_next_step,
            {"web_search": "web_search", "generate": "generate_answer"},
        )

        workflow.add_edge("web_search", "generate_answer")
        workflow.add_edge("generate_answer", END)

        return workflow.compile()

    async def _retrieve_documents(self, state: AgentState) -> AgentState:
        logger.info(f"Retrieving documents for {state["user_query"]}")

        documents, keyword = self.retriever.retrieve_documents(
            state["user_query"], top_k=5
        )
        state["keyword"] = keyword
        state["retrieved_docs"] = documents
        state["retrieval_successful"] = len(documents) > 0

        return state

    async def _grade_relevance(self, state: AgentState) -> AgentState:
        logger.info("Grading document relevance...")

        grading_prompt = ChatPromptTemplate.from_template(
            """
        You are a grading expert evaluating the relevance of retrieved documents to a user query about scikit-learn.

        User Query: {query}

        Document Content: {document}

        Document Metadata:
        - Title: {title}

        Evaluate if this document is relevant to answering the user's query. Consider:
        1. Does the content directly address the query?
        2. Does it provide useful context or background?

        Grade the relevance and provide your reasoning.
        """
        )

        grading_chain = grading_prompt | self.llm.with_structured_output(
            RelevanceGrading
        )

        relevance_scores = []
        for doc in state["retrieved_docs"]:
            try:
                result = await asyncio.wait_for(
                    grading_chain.ainvoke(
                        {
                            "query": state["user_query"],
                            "document": doc["content"],
                            "title": doc["title"],
                        }
                    ),
                    timeout=1000,
                )
                relevance_scores.append(
                    result.confidence if result.is_relevant else 0.0
                )
            except Exception as e:
                logger.error(f"Error grading document relevance: {e}")

        state["relevance_scores"] = relevance_scores
        avg_relevance = (
            sum(relevance_scores) / len(relevance_scores) if relevance_scores else 0.0
        )

        logger.info(f"Average relevance score: {avg_relevance:.2f}")

        return state

    def _decide_next_step(self, state: AgentState) -> str:
        if not state["retrieved_docs"]:
            logger.info("No documents retrieved, going to web search")
            return "web_search"

        # Use Weaviate's similarity scores directly
        weaviate_scores = [doc.get("score", 0.0) for doc in state["retrieved_docs"]]
        avg_relevance = sum(weaviate_scores) / len(weaviate_scores)
        logger.info(f"WEAVIATE RELEVANCE SCORES: {avg_relevance}")

        llm_scores = state["relevance_scores"]
        avg_relevance = sum(llm_scores) / len(llm_scores)

        
        return "web_search" if avg_relevance < 0.6 else "generate"

    async def _web_search(self, state: AgentState) -> AgentState:
        logger.info(f"Performing web search for: {state['keyword']}")

        web_results = []

        if self.web_search:
            try:
                search_results = await asyncio.wait_for(
                    self.web_search.ainvoke(
                        {"query": f"scikit-learn {state['keyword']}"}
                    ),
                    1000,
                )

                for result in search_results:
                    web_results.append(
                        {
                            "title": result.get("title", ""),
                            "content": result.get("content", ""),
                            "url": result.get("url", ""),
                            "source": "web_search",
                        }
                    )

            except Exception as e:
                logger.error(f"Web search error: {e}")
                # Create a fallback message
                web_results.append(
                    {
                        "title": "Web Search Unavailable",
                        "content": "Web search is currently unavailable. Answer will be based on available documentation.",
                        "url": "",
                        "source": "fallback",
                    }
                )
        else:
            logger.warning("Web search not configured")

        state["web_search_results"] = web_results

        return state

    async def _generate_answer(self, state: AgentState) -> AgentState:
        logger.info("Generating final answer...")

        
        history = self.session_manager.get_conversation_history(
            state["session_id"], limit=2
        )

        retrieved_context = ""
        if state["retrieved_docs"]:
            valid_docs = []
            for doc, score in zip(
                state["retrieved_docs"], state.get("relevance_scores", [])
            ):
                if score > 0.5:  # Only include reasonably relevant docs
                    url = doc["url"]

                    valid_docs.append(
                        {
                            "title": doc["title"],
                            "content": doc["content"],
                            "url": url,
                            "score": score,
                        }
                    )

            retrieved_context = "\n\n".join(
                [
                    f"**{doc['title']}**\nContent: {doc['content']}\nSource: {doc['url']}"
                    for doc in valid_docs
                ]
            )

        web_context = ""
        if state.get("web_search_results"):
            web_context = "\n\n".join(
                [
                    f"**{result['title']}**\nContent: {result['content'][:400]}...\nSource: {result.get('url', 'Web Search')}"
                    for result in state["web_search_results"][:3]  # Limit to top 3
                ]
            )

        system_prompt = """You are a helpful AI assistant specializing in scikit-learn and machine learning. 
Provide accurate, comprehensive answers based on the documentation and sources provided.

Guidelines:
- Give clear, direct answers
- Include code examples when relevant  
- Reference the provided sources
- If sources don't fully answer the question, acknowledge limitations
- Keep responses focused and practical"""

        user_prompt = f"""Query: {state["user_query"]}

Retrieved Documentation:
{retrieved_context if retrieved_context else "No relevant documentation found."}

{f"Web Search Results:\n{web_context}" if web_context else ""}

Please provide a comprehensive answer using the available information."""

        try:
            messages = [SystemMessage(content=system_prompt)]

            for msg in history:
                messages.append(msg)

            messages.append(HumanMessage(content=user_prompt))
            response = await asyncio.wait_for(self.llm.ainvoke(messages), timeout=1000)

            answer = response.content if hasattr(response, "content") else str(response)

            state["final_answer"] = answer

        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            state["final_answer"] = (
                f"I apologize, but I encountered an error while generating your answer: {str(e)}"
            )

        return state

    async def _fix_spelling(self, state: AgentState) -> AgentState:
        spelling_prompt = ChatPromptTemplate.from_template(
            """Fix any misspellings in the user's query.
                
                Query: {query}"""
        )

        spelling_chain = spelling_prompt | self.tiny_llm.with_structured_output(
            FixedSpelling
        )
        fixed_input = await asyncio.wait_for(
            spelling_chain.ainvoke({"query": state["user_query"]}), timeout=1000
        )
        state["user_query"] = fixed_input.sentence
        logger.info(f"CHATBOT UPDATE: NEW USER QUERY: {state["user_query"]}")

        return state

    async def chat(self, user_input: str, session_id: Optional[str] = None) -> str:

        
        if not session_id:
            session_id = self.session_manager.create_session()
        
        self.session_manager.save_message(session_id, "human", user_input)

        initial_state = AgentState(
            messages=[HumanMessage(content=user_input)],
            user_query=user_input,
            retrieved_docs=[],
            relevance_scores=[],
            web_search_results=[],
            final_answer="",
            session_id=session_id,
            should_search_web=False,
            retrieval_successful=False,
        )

        try:
            final_state = await asyncio.wait_for(
                self.graph.ainvoke(initial_state), timeout=1000
            )

            answer = final_state["final_answer"]

            self.session_manager.save_message(session_id, "assistant", answer)

            return answer

        except asyncio.TimeoutError:
            logger.error("Chat processing timed out")
            error_msg = "The response took too long to process. Please try again with a simpler question."
            self.session_manager.save_message(session_id, "assistant", error_msg)
            return error_msg

        except Exception as e:
            logger.error(f"Error in chat: {e}")
            error_msg = f"I apologize, but I encountered an error: {str(e)}"
            self.session_manager.save_message(session_id, "assistant", error_msg)
            return error_msg

        finally:
            gc.collect()

    def get_session_history(self, session_id: str) -> List[Dict[str, str]]:
        messages = self.session_manager.get_conversation_history(session_id, limit=20)

        history = []
        for msg in messages:
            if isinstance(msg, HumanMessage):
                history.append({"role": "user", "content": msg.content})
            elif isinstance(msg, AIMessage):
                history.append({"role": "assistant", "content": msg.content})

        return history

    def cleanup(self):
        try:
            logger.info("Cleaning up RAG chatbot resources...")

            # Close retriever connections
            if self.retriever:
                self.retriever.close()

            # Clear LLM reference
            self.llm = None

            self.tiny_llm = None

            # Clear web search
            self.web_search = None

            # Force garbage collection
            gc.collect()

            logger.info("Cleanup completed successfully")

        except Exception as e:
            logger.error(f"Error during cleanup: {e}")

    def close(self):
        """Close connections"""
        self.cleanup()


class RAGChatbotContextManager:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.chatbot = None

    def __enter__(self):
        self.chatbot = RAGChatBot(*self.args, **self.kwargs)
        return self.chatbot

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.chatbot:
            self.chatbot.cleanup()



async def main():
    with RAGChatbotContextManager(
        weaviate_host="localhost",
        weaviate_port=8080,
        tavily_api_key=tv_api,  # Add your Tavily API key here if you have one
        ollama_base_url="http://localhost:11434",
    ) as chatbot:

        session_id = chatbot.session_manager.create_session()
        print(f"Started new session: {session_id}")

        queries = [
            "How do I use ranom foerst classifier in scikit-learn?", #Misspelled on purpose to see if the model will fix the spelling
            "What's the difference between fit and fit_transform?",
            "Can you show me an example of cross-validation with scikit-learn?",
            "waht is l2 regularisation?", #Misspelled on purpose to see if the model will fix the spelling
        ]

        for query in queries:
            print(f"\n{'='*60}")
            print(f"User: {query}")
            print(f"{'='*60}")

            try:
                response = await asyncio.wait_for(
                    chatbot.chat(query, session_id), timeout=1000
                )
                print(f"Assistant: {response}")
            except asyncio.TimeoutError:
                print("Assistant: Response timed out. Please try again.")
            except Exception as e:
                print(f"Assistant: Error - {e}")


if __name__ == "__main__":
    asyncio.run(main())
