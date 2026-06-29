import os
from dotenv import load_dotenv

def load_environment_variables():
    load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("Missing API Key")