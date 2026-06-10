from dotenv import load_dotenv
load_dotenv()
import os
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model=os.getenv("MODEL_NAME"),
    openai_api_key=os.getenv("OPENAI_API_KEY"),
    openai_api_base=os.getenv("OPENAI_BASE_URL"),
)
response = llm.invoke("你好，请用一句话介绍你自己")
print(response.content)