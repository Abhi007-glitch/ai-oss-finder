import re
from typing import Dict, List, Tuple


# topic → domain (confidence 0.95)
TOPIC_DOMAIN_MAP: Dict[str, str] = {
    "llm": "llm_applications", "large-language-model": "llm_applications",
    "gpt": "llm_applications", "llama": "llm_applications", "chatbot": "llm_applications",
    "agent": "ai_agents", "autonomous-agent": "ai_agents",
    "ai-agent": "ai_agents", "multi-agent": "ai_agents",
    "rag": "rag_frameworks", "retrieval-augmented-generation": "rag_frameworks",
    "knowledge-base": "rag_frameworks",
    "stable-diffusion": "image_generation", "image-generation": "image_generation",
    "text-to-image": "image_generation", "diffusion": "image_generation",
    "text-to-speech": "voice_speech", "speech-recognition": "voice_speech",
    "voice": "voice_speech", "whisper": "voice_speech",
    "code-assistant": "code_assistants", "code-completion": "code_assistants",
    "copilot": "code_assistants", "code-generation": "code_assistants",
    "vector-database": "vector_databases", "vector-search": "vector_databases",
    "embeddings": "vector_databases", "similarity-search": "vector_databases",
    "fine-tuning": "model_infrastructure", "lora": "model_infrastructure",
    "model-training": "model_infrastructure", "inference": "model_infrastructure",
    "automation": "ai_automation", "workflow": "ai_automation",
    "nlp": "nlp_tools", "natural-language-processing": "nlp_tools",
    "sentiment": "nlp_tools", "classification": "nlp_tools",
    "computer-vision": "computer_vision", "object-detection": "computer_vision",
    "ocr": "computer_vision", "image-classification": "computer_vision",
    "saas-starter": "ai_saas", "boilerplate": "ai_saas",
    "template": "ai_saas", "nextjs-ai": "ai_saas",
}

# description keyword → (domain, confidence)
KEYWORD_DOMAIN_MAP: List[Tuple[List[str], str, float]] = [
    (["large language model", "llm", "gpt", "chatgpt", "claude", "gemini"], "llm_applications", 0.80),
    (["autonomous agent", "ai agent", "agentic", "multi-agent"], "ai_agents", 0.80),
    (["retrieval augmented", "rag pipeline", "vector retrieval"], "rag_frameworks", 0.80),
    (["image generation", "text to image", "stable diffusion", "diffusion model"], "image_generation", 0.75),
    (["text to speech", "speech recognition", "voice cloning", "tts", "asr"], "voice_speech", 0.75),
    (["code completion", "code assistant", "copilot", "autocomplete"], "code_assistants", 0.80),
    (["vector database", "vector store", "embedding store", "similarity search"], "vector_databases", 0.80),
    (["fine-tuning", "lora", "qlora", "model training", "inference server"], "model_infrastructure", 0.75),
    (["workflow automation", "ai automation", "no-code ai"], "ai_automation", 0.70),
    (["object detection", "image classification", "ocr", "computer vision"], "computer_vision", 0.75),
    (["sentiment analysis", "text classification", "named entity", "nlp"], "nlp_tools", 0.70),
]

# AI dependency → domain
DEP_DOMAIN_MAP: Dict[str, str] = {
    "transformers": "model_infrastructure", "torch": "model_infrastructure",
    "tensorflow": "model_infrastructure", "jax": "model_infrastructure",
    "langchain": "rag_frameworks", "llama-index": "rag_frameworks",
    "haystack": "rag_frameworks",
    "openai": "llm_applications", "anthropic": "llm_applications",
    "google-generativeai": "llm_applications",
    "chromadb": "vector_databases", "pinecone": "vector_databases",
    "weaviate": "vector_databases", "faiss": "vector_databases",
    "qdrant": "vector_databases",
    "diffusers": "image_generation",
    "whisper": "voice_speech", "speechbrain": "voice_speech",
    "sentence-transformers": "vector_databases",
}

COMMERCIAL_TOOLS = [
    "ChatGPT", "GPT-4", "Claude", "Gemini", "Copilot", "Cursor", "Codeium",
    "Midjourney", "DALL-E", "Adobe Firefly", "ElevenLabs", "Murf", "Suno", "Udio",
    "Notion", "Confluence", "Zapier", "Make", "n8n", "Perplexity",
    "Character.AI", "Jasper", "Copy.ai", "GitHub Copilot", "Tabnine", "Replit",
]

_COMMERCIAL_PATTERN = re.compile(
    r"(?:alternative to|open.?source|self.?hosted|replaces?|like\s+\w+\s+but)\s+(" + "|".join(COMMERCIAL_TOOLS) + ")",
    re.IGNORECASE,
)
_COMMERCIAL_SUFFIX = re.compile(
    r"(" + "|".join(COMMERCIAL_TOOLS) + r")\s+alternative",
    re.IGNORECASE,
)


class DomainClassifier:
    def classify(
        self,
        topics: List[str],
        description: str | None,
        language: str | None = None,
    ) -> Tuple[List[str], List[str]]:
        """Return (domain_tags, use_case_tags).

        Applies 4-step cascade: topics → keywords → language heuristic.
        """
        domains: Dict[str, float] = {}

        # Step 1 — topics (confidence 0.95)
        for t in topics:
            domain = TOPIC_DOMAIN_MAP.get(t.lower())
            if domain:
                domains[domain] = max(domains.get(domain, 0), 0.95)

        # Step 2 — description keywords (confidence 0.70–0.80)
        if description:
            desc_lower = description.lower()
            for keywords, domain, conf in KEYWORD_DOMAIN_MAP:
                if any(kw in desc_lower for kw in keywords):
                    domains[domain] = max(domains.get(domain, 0), conf)

        # Step 3 — language heuristic (confidence 0.40)
        if not domains and language:
            lang = language.lower()
            if lang == "python":
                domains["model_infrastructure"] = 0.40
            elif lang in ("typescript", "javascript"):
                domains["llm_applications"] = 0.40

        domain_tags = [d for d, conf in domains.items() if conf >= 0.50]

        use_case_tags = []
        if description:
            desc_lower = description.lower()
            if any(w in desc_lower for w in ["self-hosted", "self hosted", "local"]):
                use_case_tags.append("self-hosted")
            if any(w in desc_lower for w in ["api wrapper", "sdk", "client library"]):
                use_case_tags.append("api-wrapper")
            if any(w in desc_lower for w in ["docker", "kubernetes", "k8s"]):
                use_case_tags.append("containerized")

        return domain_tags, use_case_tags

    def detect_commercial_equiv(self, text: str) -> List[str]:
        """Scan text for commercial equivalent patterns."""
        found = set()
        for m in _COMMERCIAL_PATTERN.finditer(text):
            found.add(m.group(1))
        for m in _COMMERCIAL_SUFFIX.finditer(text):
            found.add(m.group(1))
        # Direct name mentions in description
        text_lower = text.lower()
        for tool in COMMERCIAL_TOOLS:
            if tool.lower() in text_lower:
                found.add(tool)
        return sorted(found)

    def detect_ai_deps(self, description: str | None, topics: List[str]) -> List[str]:
        """Detect AI library dependencies from description keywords."""
        deps = set()
        if description:
            desc_lower = description.lower()
            for dep in DEP_DOMAIN_MAP:
                if dep.replace("-", " ") in desc_lower or dep in desc_lower:
                    deps.add(dep)
        return sorted(deps)
