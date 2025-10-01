import os

class Settings:
    def __init__(self):
        self.openai_api_key = os.environ.get("OPENAI_API_KEY", "your-default-key")

    def get_secret_value(self):
        return self.openai_api_key

def get_settings():
    return Settings()

def get_default_config():
    return {"model": "gpt-4o-mini"}