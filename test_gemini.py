from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

print("1. Initializing Gemini...", flush=True)

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    max_retries=0,
    timeout=20
)

print("2. Sending request...", flush=True)

response = llm.invoke("Say hello")

print("3. Gemini response:", response.content, flush=True)
