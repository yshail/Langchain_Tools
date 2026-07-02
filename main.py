from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

# Load model
llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    pipeline_kwargs={
        "temperature": 0.7,
        "max_new_tokens": 200,
        "do_sample": True,
    },
    model_kwargs={
        "device_map": "auto",
    },
)

# Convert to ChatModel
chat_model = ChatHuggingFace(llm=llm)

# Invoke
response = chat_model.invoke("Explain what an LLM is in simple words.")

print(response.content)