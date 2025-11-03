import streamlit as st
import os
from dotenv import load_dotenv
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import GoogleGenerativeAI
from retriever import load_retriever, build_context


# -------------------------------
# Load environment variables
# -------------------------------
load_dotenv()  # This will read from .env file automatically


# -------------------------------
# Build chatbot function
# -------------------------------
def build_chatbot(memory):
    os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")

    llm = GoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)
    retriever = load_retriever(index_name="budget_faiss_index", k=6)

    prompt_template = PromptTemplate(
        input_variables=["context", "chat_history", "question"],
        template="""
You are a Budget Analysis Assistant that answers ONLY using the provided CONTEXT and chat history.

If the answer cannot be found in the CONTEXT, respond exactly with:
"I don't know — the provided documents don't contain the information needed to answer that."

CHAT HISTORY:
{chat_history}

CONTEXT:
{context}

QUESTION:
{question}

Rules:
- Use only the CONTEXT and chat history.
- Do NOT use outside knowledge.
- If answering, provide a short 3–4 sentence answer.
"""
    )

    def prepare_inputs(inputs):
        question = inputs["question"]

        chat_history_str = "\n".join(
            [f"User: {m.content}" if m.type == "human" else f"Assistant: {m.content}"
             for m in memory.chat_memory.messages]
        )

        docs = retriever.invoke(question)
        context = build_context(docs)
        return {"context": context, "chat_history": chat_history_str, "question": question}

    parser = StrOutputParser()
    main_chain = RunnableLambda(prepare_inputs) | prompt_template | llm | parser
    return main_chain


# -------------------------------
# Streamlit UI
# -------------------------------
def main():
    st.set_page_config(page_title="India's Budget Assistant", page_icon="💰")
    st.title("🇮🇳 India's Budget Assistant")
    st.caption("Ask anything about India's Budget. Type 'exit' or press **End Chat** to start over.")

    # Initialize session state
    if "memory" not in st.session_state:
        st.session_state.memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "chatbot" not in st.session_state:
        st.session_state.chatbot = build_chatbot(st.session_state.memory)

    # Display chat history cleanly
    for chat in st.session_state.chat_history:
        with st.chat_message("user" if chat["role"] == "user" else "assistant"):
            st.markdown(chat["content"])

    # Chat input box
    user_input = st.chat_input("Type your message...")

    if user_input:
        # Handle exit command
        if user_input.lower().strip() in ["exit", "quit", "bye"]:
            st.session_state.chat_history = []
            st.session_state.memory.clear()
            st.success("👋 Chat ended and memory cleared!")
            st.rerun()

        # Add user message
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        st.session_state.memory.chat_memory.add_user_message(user_input)

        # Generate bot response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = st.session_state.chatbot.invoke({"question": user_input})
                st.markdown(response)

        # Add bot message
        st.session_state.chat_history.append({"role": "assistant", "content": response})
        st.session_state.memory.chat_memory.add_ai_message(response)

        # Rerun to refresh UI
        st.rerun()

    # End chat button
    if st.button("🧹 End Chat"):
        st.session_state.chat_history = []
        st.session_state.memory.clear()
        st.success("Chat memory cleared! Start a new conversation.")
        st.rerun()


if __name__ == "__main__":
    main()
