from langchain_ollama import OllamaLLM
import streamlit as st

st.header("Research Assistant")

user_input = st.text_area("Enter your text here")

# Load model
llm = OllamaLLM(model="phi3")

if st.button("Summarize"):

    if user_input:

        with st.spinner("Generating summary..."):

            prompt = f"""
            Summarize the following text in simple words:

            {user_input}
            """

            try:
                result = llm.invoke(prompt)

                st.subheader("Summary:")
                st.write(result)

            except Exception as e:
                st.error(f"Error: {e}")

    else:
        st.warning("Please enter some text.")