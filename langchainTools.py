from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.prompts import PromptTemplate
import requests
from dotenv import load_dotenv
from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    SystemMessage,
    ToolMessage
)
load_dotenv()


model = init_chat_model(
    model="gemini-3.1-flash-lite",
    model_provider="google_genai")

@tool
def convert_currency(amount: float, from_currency: str, to_currency: str) -> float:
    """
    Convert currency from one to another using the ExchangeRate-API.
    """
    response = requests.get(f'https://v6.exchangerate-api.com/v6/31f03917ff6ca5265641d8bd/pair/{from_currency}/{to_currency}')
    data = response.json()
    if data['result'] == 'success':
        conversion_rate = data['conversion_rate']
        converted_amount = amount * conversion_rate
        return converted_amount
    else:
        return 0.0

    

model_with_tool = model.bind_tools([convert_currency])

messages =  []


messages.append(HumanMessage('Convert 10000 USD to INR.'))

result = model_with_tool.invoke(messages)

messages.append(result)


tool_call = convert_currency.invoke(result.tool_calls[0])

messages.append(tool_call)


final_result = model_with_tool.invoke(messages)

print(final_result.content)