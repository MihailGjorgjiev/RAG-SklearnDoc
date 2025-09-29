import streamlit as st
import asyncio
import threading
import time
from typing import Dict, List, Optional, Any
import logging
from datetime import datetime
import json
import os

# Import your RAG chatbot
from chatbot import RAGChatBot, SessionManager,run_async_safe,RAGChatbotContextManager

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="🤖 Scikit-Learn RAG Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better chat UI
st.markdown("""
<style>
    .chat-message {
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
        border: 1px solid #e0e0e0;
    }
    
    .user-message {
        background-color: #e3f2fd;
        border-left: 4px solid #2196f3;
    }
    
    .assistant-message {
        background-color: #f3e5f5;
        border-left: 4px solid #9c27b0;
    }
    
    .system-message {
        background-color: #fff3e0;
        border-left: 4px solid #ff9800;
        font-size: 0.9rem;
    }
    
    .metrics-container {
        background-color: #f5f5f5;
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
    }
    
    .status-indicator {
        display: inline-block;
        width: 10px;
        height: 10px;
        border-radius: 50%;
        margin-right: 8px;
    }
    
    .status-connected {
        background-color: #4caf50;
    }
    
    .status-disconnected {
        background-color: #f44336;
    }
    
    .status-processing {
        background-color: #ff9800;
        animation: pulse 1.5s infinite;
    }
    
    @keyframes pulse {
        0% { opacity: 1; }
        50% { opacity: 0.5; }
        100% { opacity: 1; }
    }
    
    .sidebar-section {
        margin: 1rem 0;
        padding: 1rem;
        background-color: #f8f9fa;
        border-radius: 8px;
    }
    
    .code-block {
        background-color: #f4f4f4;
        border: 1px solid #ddd;
        border-radius: 4px;
        padding: 1rem;
        font-family: 'Courier New', monospace;
        overflow-x: auto;
    }
</style>
""", unsafe_allow_html=True)

class StreamlitRAGInterface:
    """Streamlit interface for the RAG chatbot"""
    
    def __init__(self):
        self.chatbot = None
        self.session_manager = None
        self._initialize_session_state()
    
    def _initialize_session_state(self):
        """Initialize Streamlit session state variables"""
        if 'initialized' not in st.session_state:
            st.session_state.initialized = False
            st.session_state.chatbot_connected = False
            st.session_state.current_session_id = None
            st.session_state.chat_history = []
            st.session_state.processing = False
            st.session_state.last_response_time = None
            st.session_state.error_message = None
            st.session_state.connection_status = "disconnected"
            st.session_state.retrieval_stats = {}
            st.session_state.available_sessions = []
    
    @st.cache_resource
    def initialize_chatbot(_self, weaviate_host: str, weaviate_port: int, tavily_api_key: Optional[str], ollama_url: str):
        """Initialize the RAG chatbot (cached to maintain connection)"""
        try:
            logger.info("Initializing RAG chatbot...")
            chatbot = RAGChatBot(
                weaviate_host=weaviate_host,
                weaviate_port=weaviate_port,
                tavily_api_key=tavily_api_key,
                ollama_base_url=ollama_url
            )
            # chatbot=chatbot.chatbot
            logger.info("RAG chatbot initialized successfully")

                        # Register cleanup function
            def cleanup():
                logger.info("Cache cleanup triggered - closing chatbot connections")
                chatbot.cleanup()
            
            # Use weak reference for cleanup
            import weakref
            weakref.finalize(chatbot, cleanup)
        
            return chatbot, True
        
        except Exception as e:
            logger.error(f"Failed to initialize chatbot: {e}")
            return None, False
    
    def setup_sidebar(self):
        """Setup the sidebar with configuration and controls"""
        with st.sidebar:
            st.title("⚙️ Configuration")
            
            # Connection Settings
            with st.expander("🔗 Connection Settings", expanded=True):
                weaviate_host = st.text_input("Weaviate Host", value="localhost", key="weaviate_host")
                weaviate_port = st.number_input("Weaviate Port", value=8080, key="weaviate_port")
                ollama_url = st.text_input("Ollama URL", value="http://localhost:11434", key="ollama_url")
                tavily_api_key = st.text_input("Tavily API Key (Optional)", type="password", key="tavily_key")
                
                # Connection button
                if st.button("🔌 Connect to Services", type="primary"):
                    self._connect_services(weaviate_host, weaviate_port, tavily_api_key, ollama_url)
            
            # Connection Status
            self._display_connection_status()
            
            # Session Management
            self._display_session_management()
            
            # Chat Statistics
            self._display_chat_statistics()
            
            # System Information
            self._display_system_info()
    
    def _connect_services(self, weaviate_host: str, weaviate_port: int, tavily_api_key: Optional[str], ollama_url: str):
        """Connect to all required services"""
        with st.spinner("Connecting to services..."):
            try:
                # Initialize chatbot
                chatbot, success = self.initialize_chatbot(weaviate_host, weaviate_port, tavily_api_key, ollama_url)
                if success:
                    self.chatbot=chatbot
                if success and chatbot:
                    # Store the chatbot instance in session state
                    st.session_state.chatbot_instance = chatbot
                    self.chatbot = chatbot  # Also assign to self
                    
                    st.session_state.chatbot_connected = True
                    st.session_state.connection_status = "connected"
                    st.session_state.error_message = None
                    
                    # Create a new session if none exists
                    if not st.session_state.current_session_id:
                        st.session_state.current_session_id = chatbot.session_manager.create_session()
                    
                    st.success("✅ Successfully connected to all services!")
                    st.rerun()
                else:
                    st.session_state.chatbot_connected = False
                    st.session_state.connection_status = "disconnected"
                    st.error("❌ Failed to connect to services. Check your configuration.")
                    
            except Exception as e:
                st.session_state.chatbot_connected = False
                st.session_state.connection_status = "disconnected"
                st.session_state.error_message = str(e)
                st.error(f"❌ Connection error: {e}")
    
    def _display_connection_status(self):
        """Display current connection status"""
        st.markdown("### 📡 Connection Status")
        
        if st.session_state.connection_status == "connected":
            st.markdown('<span class="status-indicator status-connected"></span>**Connected**', unsafe_allow_html=True)
        elif st.session_state.connection_status == "processing":
            st.markdown('<span class="status-indicator status-processing"></span>**Processing**', unsafe_allow_html=True)
        else:
            st.markdown('<span class="status-indicator status-disconnected"></span>**Disconnected**', unsafe_allow_html=True)
        
        if st.session_state.error_message:
            st.error(f"Error: {st.session_state.error_message}")
    
    def _display_session_management(self):
        """Display session management controls"""
        st.markdown("### 💬 Session Management")
        
        col1, col2 = st.columns([3, 1])
        
        with col1:
            if st.session_state.current_session_id:
                st.info(f"**Current Session:** {st.session_state.current_session_id}")
            else:
                st.warning("No active session")
        
        with col2:
            if st.button("🆕 New", help="Start a new conversation session"):
                self._create_new_session()
        
        # Session actions
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🧹 Clear Chat", help="Clear current conversation"):
                st.session_state.chat_history = []
                st.rerun()
        
        with col2:
            if st.button("📥 Export", help="Export conversation history"):
                self._export_conversation()
    
    def _display_chat_statistics(self):
        """Display chat statistics"""
        st.markdown("### 📊 Statistics")
        
        stats = st.session_state.get('retrieval_stats', {})
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Messages", len(st.session_state.chat_history))
            st.metric("Documents Retrieved", stats.get('total_docs', 0))
        
        with col2:
            if st.session_state.last_response_time:
                st.metric("Last Response", f"{st.session_state.last_response_time:.2f}s")
            st.metric("Avg Relevance", f"{stats.get('avg_relevance', 0):.2f}")
    
    def _display_system_info(self):
        """Display system information"""
        with st.expander("🔧 System Information"):
            st.markdown("""
            **Services:**
            - 🤖 Ollama (llama3.1:8b)
            - 🧠 Weaviate Vector DB
            - 🌐 Tavily Web Search
            - 📚 Scikit-learn Docs
            
            **Features:**
            - ✅ Conversation Memory
            - ✅ Document Retrieval
            - ✅ Relevance Grading  
            - ✅ Web Search Fallback
            - ✅ Source Attribution
            """)
    
    def _create_new_session(self):
        """Create a new chat session"""
        chatbot = st.session_state.get('chatbot_instance') or self.chatbot
        if chatbot:
            new_session_id = chatbot.session_manager.create_session()
            st.session_state.current_session_id = new_session_id
            st.session_state.chat_history = []
            st.success(f"Started new session: {new_session_id}")
            st.rerun()
        else:
            st.error("Please connect to services first")
    
    def _export_conversation(self):
        """Export conversation history"""
        if st.session_state.chat_history:
            conversation_data = {
                "session_id": st.session_state.current_session_id,
                "timestamp": datetime.now().isoformat(),
                "messages": st.session_state.chat_history
            }
            
            json_str = json.dumps(conversation_data, indent=2)
            st.download_button(
                label="📥 Download Conversation",
                data=json_str,
                file_name=f"conversation_{st.session_state.current_session_id}.json",
                mime="application/json"
            )
    
    def display_chat_interface(self):
        """Display the main chat interface"""
        st.title("🤖 Scikit-Learn RAG Assistant")
        st.markdown("Ask me anything about scikit-learn! I'll search through the official documentation and provide comprehensive answers.")
        
        # Debug information
        chatbot = st.session_state.get('chatbot_instance') or self.chatbot
        st.sidebar.markdown(f"**Debug Info:**")
        st.sidebar.markdown(f"- Session chatbot: {'✅' if st.session_state.get('chatbot_instance') else '❌'}")
        st.sidebar.markdown(f"- Self chatbot: {'✅' if self.chatbot else '❌'}")
        st.sidebar.markdown(f"- Connected: {'✅' if st.session_state.chatbot_connected else '❌'}")

        # Check connection status
        if not st.session_state.chatbot_connected or not chatbot:
            st.warning("⚠️ Please connect to services using the sidebar before chatting.")
            return
        
        # Chat container
        chat_container = st.container()
        
        # Display chat history
        with chat_container:
            self._display_chat_history()
        
        # Chat input (at the bottom)
        self._display_chat_input()
    
    def _display_chat_history(self):
        """Display the conversation history"""
        for message in st.session_state.chat_history:
            if message["role"] == "user":
                with st.chat_message("user"):
                    st.markdown(message["content"])
            
            elif message["role"] == "assistant":
                with st.chat_message("assistant"):
                    st.markdown(message["content"])
                    
                    # Display metadata if available
                    if "metadata" in message:
                        with st.expander("📄 Sources & Details"):
                            self._display_response_metadata(message["metadata"])
            
            elif message["role"] == "system":
                st.markdown(f"""
                <div class="chat-message system-message">
                    <strong>System:</strong> {message["content"]}
                </div>
                """, unsafe_allow_html=True)
    
    def _display_response_metadata(self, metadata: Dict[str, Any]):
        """Display response metadata (sources, timing, etc.)"""
        
        # Retrieved documents
        if metadata.get("retrieved_docs"):
            st.markdown("**📚 Retrieved Documents:**")
            for i, doc in enumerate(metadata["retrieved_docs"][:3]):  # Show top 3
                st.markdown(f"""
                **{i+1}. {doc.get('title', 'Untitled')}**  
                *Relevance: {doc.get('score', 0):.2f}*  
                [Source]({doc.get('url', '#')})
                """)
        
        # Web search results
        if metadata.get("web_search_results"):
            st.markdown("**🌐 Web Search Results:**")
            for result in metadata["web_search_results"][:2]:  # Show top 2
                st.markdown(f"**{result.get('title', 'Untitled')}**  \n[Source]({result.get('url', '#')})")
        
        # Response timing
        if metadata.get("response_time"):
            st.markdown(f"**⏱️ Response Time:** {metadata['response_time']:.2f} seconds")
        
        # Relevance scores
        if metadata.get("avg_relevance"):
            st.markdown(f"**📊 Average Relevance:** {metadata['avg_relevance']:.2f}")
    
    def _display_chat_input(self):
        """Display chat input and handle user messages"""
        
        # Chat input
        user_input = st.chat_input(
            placeholder="Ask about scikit-learn... (e.g., 'How do I use RandomForestClassifier?')",
            disabled=st.session_state.processing or not st.session_state.chatbot_connected
        )
        
        if user_input and not st.session_state.processing:
            # Add user message to history
            st.session_state.chat_history.append({
                "role": "user",
                "content": user_input,
                "timestamp": datetime.now().isoformat()
            })
            
            # Process the message
            self._process_user_message(user_input)
    
    def _process_user_message(self, user_input: str):
        """Process user message and get chatbot response"""
        chatbot = st.session_state.get('chatbot_instance') or self.chatbot
        
        if not chatbot:
            st.error("❌ Chatbot not connected. Please connect to services first.")
            return
        # Set processing state
        st.session_state.processing = True
        st.session_state.connection_status = "processing"
        
        # Create placeholder for response
        response_placeholder = st.empty()
        
        with response_placeholder.container():
            with st.chat_message("assistant"):
                message_placeholder = st.empty()
                message_placeholder.markdown("🤔 Thinking...")
                
                # Get response from chatbot
                start_time = time.time()
                
                try:
                    response=run_async_safe(
                        chatbot.chat(user_input, st.session_state.current_session_id),
                        timeout=1000
                    )
                    # Run async chat function
                    
                    response_time = time.time() - start_time
                    
                    # Update response
                    message_placeholder.markdown(response)
                    
                    # Add assistant message to history
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": response,
                        "timestamp": datetime.now().isoformat(),
                        "metadata": {
                            "response_time": response_time,
                            # Add more metadata as needed
                        }
                    })
                    
                    # Update session state
                    st.session_state.last_response_time = response_time
                    st.session_state.connection_status = "connected"
                    
                except Exception as e:
                    error_msg = f"❌ Error: {str(e)}"
                    message_placeholder.markdown(error_msg)
                    
                    st.session_state.chat_history.append({
                        "role": "system",
                        "content": f"Error occurred: {str(e)}",
                        "timestamp": datetime.now().isoformat()
                    })
                    
                    st.session_state.connection_status = "disconnected"
                    logger.error(f"Chat error: {e}")
                
                finally:
                    # Reset processing state
                    st.session_state.processing = False
        
        # Rerun to update the interface
        st.rerun()
    
    def run(self):
        """Main application entry point"""
        # Setup sidebar
        self.setup_sidebar()
        
        # Display main chat interface
        self.display_chat_interface()

# Example usage and quick start guide
def display_quick_start():
    """Display quick start guide if no connection"""
    if not st.session_state.get('chatbot_connected', False):
        st.markdown("""
        ## 🚀 Quick Start Guide
        
        1. **Start Weaviate**: Make sure your Docker Weaviate container is running
           ```bash
           docker run -p 8080:8080 -p 50051:50051 cr.weaviate.io/semitechnologies/weaviate:1.21.2
           ```
        
        2. **Start Ollama**: Ensure Ollama is running with llama3.1:8b
           ```bash
           ollama serve
           ollama pull llama3.1:8b
           ollama pull nomic-embed-text
           ```
        
        3. **Configure Connection**: Use the sidebar to connect to your services
        
        4. **Start Chatting**: Ask questions about scikit-learn!
        
        ### 💡 Example Questions:
        - "How do I use RandomForestClassifier?"
        - "What's the difference between fit and fit_transform?"
        - "Show me cross-validation examples"
        - "How to handle missing data in scikit-learn?"
        """)

# Main application
def main():
    """Main Streamlit application"""
    
    # Initialize the interface
    interface = StreamlitRAGInterface()
    
    # Display quick start if not connected
    if not st.session_state.get('chatbot_connected', False):
        display_quick_start()
    
    # Run the main interface
    interface.run()

if __name__ == "__main__":
    main()