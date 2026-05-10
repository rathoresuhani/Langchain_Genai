from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

load_dotenv()

embedding = OpenAIEmbeddings(model='text-embedding-3-large',dimensions=300)

documents = [
  "Virat Kohli is a great cricketer known for his aggressive batting style and leadership skills.",
  "Sachin Tendulkar is a legendary cricketer who holds numerous records and is often referred to as the 'God of Cricket'.",
  "MS Dhoni is a former Indian cricketer and captain of the Indian national team, known for his calm demeanor and exceptional wicket-keeping skills."
]

query = "tell me about MS Dhoni"

doc_embeddings = embedding.embed_documents(documents)
query_embedding = embedding.embed_query(query)

scores = cosine_similarity([query_embedding], doc_embeddings)

index,score = sorted(list(enumerate(scores)),key=lambda x:x[1])[-1]

print(query)
print(documents[index])
