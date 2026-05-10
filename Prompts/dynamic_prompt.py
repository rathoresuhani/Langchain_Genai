from langchain_core.prompts import PromptTemplate

from langchain_ollama import OllamaLLM
import streamlit as st
st.header("Research Paper Assistant")

paper_input = st.selectbox(
  "Select Research Paper name",
   [
        "Attention Is All You Need",
        "BERT: Pre-training of Deep Bidirectional Transformers",
        "GPT-3: Language Models are Few-Shot Learners",
        "Diffusion Models Beat GANs on Image Synthesis"
    ]
)
style_input = st.selectbox(
  "Select Explanation Style",
    [
        "Beginner-Friendly",
        "Technical",
        "Code-Oriented",
        "Mathematical"
    ]
)

length_input = st.selectbox(
  "Select Explanation Length",
    [
        "Short (1-2 paragraphs)",
        "Medium (3-5 paragraphs)",
        "Long (detailed explanation)"
    ]
)
template = """
You are an AI Research Assistant.

Explain the research paper:
"{paper}"

Explanation Style:
{style}

Explanation Length:
{length}

Requirements:
- Explain in simple and clear language.
- Use examples wherever possible.
- If mathematical, include formulas.
- If code-oriented, include pseudocode or implementation ideas.
"""

prompt_template = PromptTemplate(
    input_variables=["paper", "style", "length"],
    template=template
)

llm = OllamaLLM(model="phi3")
if st.button("Generate Explanation"):
  with st.spinner("Generating explanation..."):
    final_prompt = prompt_template.format(
            paper=paper_input,
            style=style_input,
            length=length_input
        )
    try:
      result = llm.invoke(final_prompt)
      st.subheader("Explanation:")
      st.write(result)
    except Exception as e:
      st.error(f"Error: {e}")
    
