from langchain_ollama import OllamaLLM
import streamlit as st
import json
import os

st.set_page_config(
  page_title="AI Chatbot",page_icon="🤖",
  layout="centered"
  )

st.title("🤖 AI Chatbot")

llm = OllamaLLM(model="phi3")

CHAT_FILE = "chat_history.json"

if os.path.exists(CHAT_FILE):

    with open(CHAT_FILE, "r") as file:
        st.session_state.messages = json.load(file)

else:
    st.session_state.messages = []

for message in st.session_state.messages:
  with st.chat_message(message["role"]):
    st.markdown(message["content"])

user_input = st.chat_input("Type your message here...")

if user_input:
  st.session_state.messages.append({
    "role":"user",
    "content": user_input
  })
  with st.chat_message("user"):
    st.markdown(user_input)

  with st.chat_message("assistant"):
    with st.spinner("Thinking..."):
      try:
        result = llm.invoke(user_input)
        st.markdown(result)
        st.session_state.messages.append({
          "role":"assistant",
          "content":result
        })
        with open(CHAT_FILE, "w") as file:
            json.dump(st.session_state.messages, file, indent=4)
      except Exception as e:
        st.error(f"Error:{e}")