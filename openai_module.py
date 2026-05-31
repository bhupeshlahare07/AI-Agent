from dotenv import load_dotenv
from openai import OpenAI, RateLimitError
import os

# Load environment variables from .env file
load_dotenv()

#create an instance of the OpenAI class
openai_client = OpenAI(api_key = os.getenv("OPENAI_API_KEY"))

def generate_text_basic(prompt: str, model = "gpt-3.5-turbo", system_prompt: str = "You are a helpfull ai assistant"):
    try:
        response = openai_client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
                ]
            )
    except RateLimitError as exc:
        raise RuntimeError(
            "OpenAI rejected the request because your account or project has no available quota. "
            "Check your OpenAI Platform billing, credits, and usage limits."
        ) from exc

    return response.choices[0].message.content
