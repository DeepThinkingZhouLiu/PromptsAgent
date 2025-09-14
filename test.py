from dotenv import load_dotenv
import os

load_dotenv("./SK.env")

api_key = os.environ.get("API_KEY")
base_url = os.environ.get("BASE_URL")
model = os.environ.get("MODEL_NAME")

print(api_key, base_url, model)