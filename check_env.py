import os
from dotenv import load_dotenv

load_dotenv()
api_id = os.getenv("TELEGRAM_API_ID", "")
api_hash = os.getenv("TELEGRAM_API_HASH", "")

print("api_id   -> only digits:", api_id.isdigit(), "| length:", len(api_id))
print("api_hash -> length:", len(api_hash),
      "| only 0-9 a-f:", all(c in "0123456789abcdef" for c in api_hash))