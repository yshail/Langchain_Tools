from langchain.chat_models import init_chat_model
from langchain_core.prompts import PromptTemplate
import time

from dotenv import load_dotenv
load_dotenv()

model = init_chat_model(
    model="gemini-2.5-flash",
    model_provider="google_genai"
)

start = time.time()

prompt1 = PromptTemplate(template="Explain the following topic in detail {topic}.", input_variables=["topic"])
template1 = prompt1.invoke({"topic": "India's economy"})

result1 = model.invoke(template1)

print("Time of First Response: ", time.time() - start)
start = time.time()
prompt2 = PromptTemplate(template="Summarize the following text in single line {text}.", input_variables=["text"])
template2 = prompt2.invoke({"text": result1.content})

result2 = model.invoke(template2)
print("Time of Second Response: ", time.time() - start)

print("-------------------------------------------------------\n",result2.content)
    