from langchain.chat_models import init_chat_model
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
load_dotenv()

model = init_chat_model(
    model="gemini-2.5-flash",
    model_provider="google_genai"
)

template1 = PromptTemplate(template="Explain the following topic in detail {topic}.", input_variables=["topic"])
template2 = PromptTemplate(template="Summarize the following text in single line {text}.", input_variables=["text"])

parser = StrOutputParser()

chain = template1 | model | parser | template2 | model | parser

result = chain.invoke({"topic": "India's economy"})

print(result)