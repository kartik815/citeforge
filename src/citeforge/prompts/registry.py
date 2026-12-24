from langchain_core.prompts import ChatPromptTemplate

PROMPT_REGISTRY: dict[str, ChatPromptTemplate] = {
    "baseline_v1":ChatPromptTemplate.from_messages([
            (
            "system",
            "You are a concise technical assistant. Answer strictly from your "
            "existing knowledge. If you are not sure, say 'INSUFFICIENT_EVIDENCE'. "
            "Do not invent citation IDs or URLs.",
        ),
        (
            "human",
            "{question}",
        ),        
    ])
}