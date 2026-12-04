
from __future__ import annotations

from src.config.settings import Settings, get_settings


class ModelProvider:
    """Select and initialize LLM and embedding providers."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def get_llm(self):
        provider = self.settings.LLM_PROVIDER

        if provider == "openai":
            return self._openai_llm()

        if provider == "groq":
            return self._groq_llm()

        if provider == "google":
            return self._google_llm()

        raise ValueError(
            f"Unknown LLM_PROVIDER: {provider!r}"
        )

    def get_embeddings(self):
        provider = self.settings.EMBEDDING_PROVIDER

        if provider == "openai":
            return self._openai_embeddings()

        if provider == "google":
            return self._google_embeddings()

        raise ValueError(
            f"Unknown EMBEDDING_PROVIDER: {provider!r}"
        )

    def _openai_llm(self):
        from langchain_openai import ChatOpenAI

        self.settings.check_openai_key()

        return ChatOpenAI(
            api_key=self.settings.OPENAI_API_KEY,
            model=self.settings.OPENAI_CHAT_MODEL,
            temperature=self.settings.LLM_TEMPERATURE,
        )

    def _groq_llm(self):
        from langchain_groq import ChatGroq

        self.settings.check_groq_key()

        if not self.settings.GROQ_CHAT_MODEL:
            raise ValueError("GROQ_CHAT_MODEL is missing.")

        return ChatGroq(
            api_key=self.settings.GROQ_API_KEY,
            model=self.settings.GROQ_CHAT_MODEL,
            temperature=self.settings.LLM_TEMPERATURE,
        )

    def _google_llm(self):
        from langchain_google_genai import ChatGoogleGenerativeAI

        self.settings.check_google_key()

        if not self.settings.GOOGLE_CHAT_MODEL:
            raise ValueError("GOOGLE_CHAT_MODEL is missing.")

        return ChatGoogleGenerativeAI(
            google_api_key=self.settings.GOOGLE_API_KEY,
            model=self.settings.GOOGLE_CHAT_MODEL,
            temperature=self.settings.LLM_TEMPERATURE,
        )

    def _openai_embeddings(self):
        from langchain_openai import OpenAIEmbeddings

        self.settings.check_openai_key()

        if not self.settings.OPENAI_EMBEDDING_MODEL:
            raise ValueError("OPENAI_EMBEDDING_MODEL is missing.")

        return OpenAIEmbeddings(
            api_key=self.settings.OPENAI_API_KEY,
            model=self.settings.OPENAI_EMBEDDING_MODEL,
        )

    def _google_embeddings(self):
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        self.settings.check_google_key()

        if not self.settings.GOOGLE_EMBEDDING_MODEL:
            raise ValueError("GOOGLE_EMBEDDING_MODEL is missing.")

        return GoogleGenerativeAIEmbeddings(
            google_api_key=self.settings.GOOGLE_API_KEY,
            model=self.settings.GOOGLE_EMBEDDING_MODEL,
        )
