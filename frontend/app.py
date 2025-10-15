# frontend/app.py
import streamlit as st
import requests
import json

# --- Page Configuration ---
st.set_page_config(
    page_title="🚀 AI Playground",
    page_icon="🤖",
    layout="wide"
)

# --- API Configuration ---
BACKEND_URL = "http://localhost:8000"

# --- Page Title (Centered) ---
# FIX: Use st.markdown with HTML to center the text
st.markdown("<h1 style='text-align: center;'>🚀 Welcome to the AI Playground!</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Dynamically select your stack and build the ultimate chatbot!</p>", unsafe_allow_html=True)


# --- Session State Initialization ---
if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'pipeline_ready' not in st.session_state:
    st.session_state.pipeline_ready = False

# --- Sidebar for Configuration ---
with st.sidebar:
    st.header("🛠️ Configure Your Pipeline")

    # Define options based on the backend config
    embedding_options = ["BGE", "all-MiniLM"]
    db_options = ["Weaviate", "Redis"]
    llm_options = ["Llama 3 (8B)", "GPT-J (6B)"]

    # Selection boxes
    selected_embedding = st.selectbox("1. Choose an Embedding Model", embedding_options)
    selected_db = st.selectbox("2. Choose a Vector Database", db_options)
    selected_llm = st.selectbox("3. Choose an LLM", llm_options)

    # Setup button
    if st.button("Set Up Pipeline", type="primary"):
        with st.spinner("Configuring the AI pipeline... Please wait."):
            try:
                payload = {
                    "embedding_model": selected_embedding,
                    "vector_db": selected_db,
                    "llm": selected_llm
                }
                response = requests.post(f"{BACKEND_URL}/setup", json=payload)
                if response.status_code == 200:
                    st.success("Pipeline is set up and ready to go! 🎉")
                    st.session_state.pipeline_ready = True
                    # Clear chat on new setup
                    st.session_state.messages = []
                else:
                    st.error(f"Failed to set up pipeline: {response.text}")
                    st.session_state.pipeline_ready = False
            except requests.exceptions.ConnectionError:
                st.error("Connection failed. Is the backend server running?")

    st.markdown("---")
    # Bonus MCP Server Integration
    with st.expander("🌟 Bonus: MCP Server"):
        st.write("Add external knowledge to your chatbot!")
        wiki_topic = st.text_input("Enter a Wikipedia Topic to Ingest")
        if st.button("Ingest Data"):
            if not st.session_state.pipeline_ready:
                st.warning("Please set up the pipeline before ingesting data.")
            elif not wiki_topic:
                st.warning("Please enter a Wikipedia topic.")
            else:
                with st.spinner(f"Ingesting '{wiki_topic}'... This may take a moment."):
                    try:
                        payload = {"source": "wikipedia", "query": wiki_topic}
                        response = requests.post(f"{BACKEND_URL}/ingest", json=payload)
                        if response.status_code == 200:
                            st.success(response.json().get("message", "Ingestion complete!"))
                        else:
                            st.error(f"Ingestion failed: {response.text}")
                    except requests.exceptions.ConnectionError:
                        st.error("Connection failed. Is the backend server running?")


# --- Main Chat Interface (Centered Header) ---
st.markdown("<h2 style='text-align: center;'>💬 Chat with Your Custom AI</h2>", unsafe_allow_html=True)


if not st.session_state.pipeline_ready:
    st.warning("Please configure and set up your pipeline in the sidebar to begin chatting.")
else:
    # Display chat messages from history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Accept user input
    if prompt := st.chat_input("What would you like to ask?"):
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Get assistant response
        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            message_placeholder.markdown("Thinking...")
            try:
                payload = {"query": prompt, "session_id": "123"} # Session ID can be expanded later
                response = requests.post(f"{BACKEND_URL}/chat", json=payload)
                if response.status_code == 200:
                    assistant_response = response.json().get("response", "Sorry, I couldn't get a response.")
                    message_placeholder.markdown(assistant_response)
                    st.session_state.messages.append({"role": "assistant", "content": assistant_response})
                else:
                    error_message = f"Error: {response.text}"
                    message_placeholder.markdown(error_message)
                    st.session_state.messages.append({"role": "assistant", "content": error_message})
            except requests.exceptions.ConnectionError:
                error_message = "Connection Error: Could not reach the backend. Please ensure it's running."
                message_placeholder.markdown(error_message)
                st.session_state.messages.append({"role": "assistant", "content": error_message})
