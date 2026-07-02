from langchain.chat_models import init_chat_model
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser
from dotenv import load_dotenv
load_dotenv()

model = init_chat_model(
    model="gemini-3.1-flash-lite",
    model_provider="google_genai"
)


class Person(BaseModel):
    name: str = Field(description="A long Yadav name of the person")
    age: int = Field(description="The age of the person", ge=18)
    city: str = Field(description="The city where the person lives")
    
parser = PydanticOutputParser(pydantic_object=Person)

template = PromptTemplate(
    template="Generate the name, age and city of a fictional person in {place} {format_instructions}.",
    input_variables=["place"],
    partial_variables={"format_instructions": parser.get_format_instructions()},
)
# Manual Pipeline
prompt = template.invoke({"place": "Mumbai "})
output = model.invoke(prompt)
result = parser.parse(output.content)
print(result)


# Using chains
# chain = template | model | parser
# result = chain.invoke({"place": "Agra"})
# print(result)
