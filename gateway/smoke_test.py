import os
import redis
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

providers = {
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/",
               os.environ["GEMINI_API_KEY"], os.environ["GEMINI_MODEL"]),
    "ollama": ("http://localhost:11434/v1", "ollama", os.environ["OLLAMA_MODEL"]),
}

for name, (url, key, model) in providers.items():
    try:
        client = OpenAI(base_url=url, api_key=key, max_retries=0, timeout=60)
        r = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Say hi in five words."}],
        )
        print("OK  ", name, "->", r.choices[0].message.content, "|", r.usage)
    except Exception as e:
        print("FAIL", name, "->", e)

try:
    redis.from_url(os.environ["REDIS_URL"]).ping()
    print("OK   redis")
except Exception as e:
    print("FAIL redis ->", e)