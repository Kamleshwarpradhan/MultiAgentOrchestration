from typing import Any, Literal
from langchain_google_genai import ChatGoogleGenerativeAI
from orchestrator.config import settings

AgentRole = Literal["supervisor", "specialist", "reviewer"]


def extract_message_text(message_or_content: Any) -> str:
    """Extract plain text from a LangChain AIMessage or Gemini content-block list."""
    content = getattr(message_or_content, "content", message_or_content)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and ("text" in block or block.get("type") == "text"):
                parts.append(str(block.get("text", "")))
        return "\n".join(p for p in parts if p).strip()
    return str(content)


def get_llm(
    role: AgentRole,
    temperature: float = 0.0,
) -> ChatGoogleGenerativeAI:
    """Return a configured Gemini chat model for the given agent role."""
    role_to_model = {
        "supervisor": settings.supervisor_model,
        "specialist": settings.specialist_model,
        "reviewer": settings.reviewer_model,
    }
    if role not in role_to_model:
        raise ValueError(f"Unknown agent role: '{role}'")

    model_name = role_to_model[role]
    if not model_name:
        raise ValueError(f"Model name for role '{role}' is empty in settings/.env")
    if not settings.gemini_api_key:
        raise ValueError("gemini_api_key is required to create an LLM client")

    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=settings.gemini_api_key,
        temperature=temperature,
        timeout=60,
        max_retries=2,
    )
