import os
import re
import time
import urllib.parse
import datetime
from collections import defaultdict
from typing import List, Literal
import feedparser
import requests
from bs4 import BeautifulSoup
from fastapi import FastAPI, HTTPException, Request, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# --- RATE LIMITING SETTINGS ---
MAX_REQUESTS_PER_IP = 5      # Max searches per user per day
MAX_TOTAL_REQUESTS = 50      # Max searches for the entire app per day

daily_usage = defaultdict(int)
current_day = datetime.date.today()

def check_rate_limit(request: Request):
    global current_day, daily_usage
    today = datetime.date.today()

    if today != current_day:
        current_day = today
        daily_usage.clear()

    # Get IP on Vercel
    client_ip = request.headers.get('x-forwarded-for', request.client.host if request.client else "unknown")
    if client_ip:
        client_ip = client_ip.split(',')[0].strip()

    total_today = sum(daily_usage.values())

    if total_today >= MAX_TOTAL_REQUESTS:
        raise HTTPException(status_code=429, detail="The server's daily AI limit has been reached. Please try again tomorrow!")

    if daily_usage[client_ip] >= MAX_REQUESTS_PER_IP:
        raise HTTPException(status_code=429, detail="You have reached your personal daily limit. Thanks for testing!")

    daily_usage[client_ip] += 1

# --- DATA MODELS ---
class Company(BaseModel):
    id: int = Field(description="Unique numeric ID for the company")
    label: str = Field(description="The official name of the company")
    domain: str = Field(description="The web domain of the company for fetching logos (e.g., apple.com)")
    size: int = Field(description="Estimated relative market power or size (10 to 100)")
    description: str = Field(description="Short AI description of 2-3 sentences about the company")

class Relation(BaseModel):
    from_id: int = Field(description="ID of the source company")
    to_id: int = Field(description="ID of the target company")
    relation_type: Literal['ownership', 'partnership', 'competitor'] = Field(description="Type of relationship")
    description: str = Field(description="Short title of the relationship")
    strength: int = Field(description="Intensity of the relationship (1 to 10)")
    details: str = Field(description="Detailed AI explanation of 2-3 sentences")

class NetworkData(BaseModel):
    companies: List[Company]
    relations: List[Relation]

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/91.0.4472.124 Safari/537.36'
}

def clean_html(html_content: str) -> str:
    if not html_content:
        return ""
    soup = BeautifulSoup(html_content, "html.parser")
    return soup.get_text(separator=" ", strip=True)

def scrape_google_news(topic: str, max_articles: int = 6) -> str:
    encoded_topic = urllib.parse.quote(topic)
    url = f"https://news.google.com/rss/search?q={encoded_topic}&hl=en-US&gl=US&ceid=US:en"
    try:
        response = requests.get(url, headers=HEADERS, timeout=4)
        feed = feedparser.parse(response.content)
        if not feed.entries:
            return ""

        text_context = "--- RECENT NEWS ---\n"
        for entry in feed.entries[:max_articles]:
            text_context += f"Title: {entry.title}\n"
            summary = clean_html(entry.get('description', ''))
            if summary:
                text_context += f"Details: {summary}\n"
            text_context += "\n"
        return text_context
    except Exception as e:
        print(f"News scrape error: {e}")
        return ""

def scrape_wikipedia_context(topic: str) -> str:
    search_url = f"https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={urllib.parse.quote(topic)}&utf8=&format=json"
    try:
        response = requests.get(search_url, headers=HEADERS, timeout=4)
        if response.status_code != 200:
            return ""

        data = response.json()
        if data.get('query', {}).get('search'):
            top_title = data['query']['search'][0]['title']

            page_url = f"https://en.wikipedia.org/w/api.php?action=query&prop=extracts&exintro&explaintext&titles={urllib.parse.quote(top_title)}&format=json"
            page_resp = requests.get(page_url, headers=HEADERS, timeout=4)

            if page_resp.status_code == 200:
                page_data = page_resp.json()
                pages = page_data.get('query', {}).get('pages', {})
                for page_id, page_info in pages.items():
                    if 'extract' in page_info and page_info['extract'].strip():
                        return f"--- WIKIPEDIA ({top_title}) ---\n{page_info['extract']}\n\n"
    except Exception as e:
        print(f"Wikipedia scrape error: {e}")
    return ""

# In-memory cache so once a working, low-token model is found, we reuse it immediately
_CACHED_MODELS: dict[int, str] = {}

# Non-text or specialized models to ignore during automatic model discovery
_EXCLUDED_MODEL_KEYWORDS = (
    "tts", "image", "live", "transcribe", "embedding", "aqa",
    "imagen", "veo", "lyria", "robotics", "nano-banana", "omni",
    "gemma", "learnlm", "cyber", "vision"
)

def _extract_version_tuple(model_name: str) -> tuple[int, int]:
    """Extracts (major, minor) version numbers from a model ID for sorting."""
    match = re.search(r"gemini-(\d+)(?:\.(\d+))?", model_name)
    if not match:
        return (0, 0)
    return (int(match.group(1)), int(match.group(2) or 0))

def _discover_lightest_models(client: genai.Client, compute: int) -> List[str]:
    """
    Queries the Gemini API live catalog and returns supported text models
    ranked from lowest token/cost tier to highest, preferring newest versions.
    """
    candidates = []
    try:
        for m in client.models.list():
            raw_name = getattr(m, "name", "") or ""
            name = raw_name.replace("models/", "").strip()
            if not name.startswith("gemini-"):
                continue
            if any(bad in name.lower() for bad in _EXCLUDED_MODEL_KEYWORDS):
                continue

            actions = (
                getattr(m, "supported_actions", None)
                or getattr(m, "supported_generation_methods", None)
                or []
            )
            if actions and "generateContent" not in actions:
                continue

            lower = name.lower()
            major, minor = _extract_version_tuple(lower)

            # Rank by efficiency tier (0 = fewest tokens / cheapest)
            if compute == 3:
                if "hydrogen" in lower:
                    tier = 0
                elif "flash" in lower and "lite" not in lower:
                    tier = 1
                elif "flash-lite" in lower:
                    tier = 2
                else:
                    tier = 3
            else:
                if "flash-lite" in lower:
                    tier = 0
                elif "hydrogen" in lower:
                    tier = 1
                elif "flash" in lower:
                    tier = 2
                else:
                    tier = 3

            # Prefer stable over preview when same tier & version
            is_preview = 1 if ("preview" in lower or "exp" in lower) else 0
            candidates.append(((tier, -major, -minor, is_preview), name))

        candidates.sort(key=lambda item: item[0])
        return [name for _, name in candidates[:6]]
    except Exception as e:
        print(f"Model auto-discovery error: {e}")
        return []

def _build_config(model_name: str, compute: int, include_thinking: bool = True) -> types.GenerateContentConfig:
    """
    Builds a token-efficient GenerateContentConfig.
    Limits hidden thinking tokens so free-tier quotas last much longer.
    """
    kwargs = {
        "response_mime_type": "application/json",
        "response_schema": NetworkData,
    }

    if include_thinking and hasattr(types, "ThinkingConfig") and hasattr(types, "ThinkingLevel"):
        lower = model_name.lower()
        # Gemini 4 and Pro models require at least LOW; Flash-Lite supports MINIMAL
        supports_minimal = ("flash-lite" in lower or "3-flash" in lower or "3.5-flash" in lower or "3.6-flash" in lower)
        if compute == 1:
            level = types.ThinkingLevel.MINIMAL if supports_minimal else types.ThinkingLevel.LOW
        elif compute == 2:
            level = types.ThinkingLevel.MINIMAL if supports_minimal else types.ThinkingLevel.LOW
        else:
            level = types.ThinkingLevel.MEDIUM

        kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=level)

    return types.GenerateContentConfig(**kwargs)

def _call_model(client: genai.Client, model_name: str, prompt: str, compute: int) -> NetworkData:
    """Calls a single Gemini model, falling back cleanly if thinking_level isn't supported."""
    try:
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=_build_config(model_name, compute, include_thinking=True),
        )
        return NetworkData.model_validate_json(response.text)
    except Exception as e:
        err_msg = str(e).lower()
        # If a future model rejects thinking_level, retry once with default thinking settings
        if "400" in err_msg and "thinking" in err_msg:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=_build_config(model_name, compute, include_thinking=False),
            )
            return NetworkData.model_validate_json(response.text)
        raise

def extract_network_data(news_text: str, topic: str, companies: int = 20, compute: int = 2) -> NetworkData:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not set in Environment Variables!")

    client = genai.Client(api_key=api_key)

    # Optional manual override via Vercel Environment Variable (GEMINI_MODEL)
    env_override = os.environ.get("GEMINI_MODEL", "").strip()

    # Rolling Google aliases auto-update when older models retire; Flash-Lite uses the fewest tokens
    if compute == 3:
        preferred_models = [
            "gemini-4-hydrogen",
            "gemini-flash-latest",
            "gemini-3.8-flash",
            "gemini-flash-lite-latest",
            "gemini-3.5-flash-lite",
        ]
        depth_instruction = "Include major players as well as key subsidiaries and indirect competitors."
    elif compute == 1:
        preferred_models = [
            "gemini-flash-lite-latest",
            "gemini-3.5-flash-lite",
            "gemini-4-hydrogen",
            "gemini-flash-latest",
        ]
        depth_instruction = "Keep it strictly to the biggest and most well-known key players."
    else:
        preferred_models = [
            "gemini-flash-lite-latest",
            "gemini-3.5-flash-lite",
            "gemini-4-hydrogen",
            "gemini-flash-latest",
        ]
        depth_instruction = "Provide a balanced, accurate corporate network."

    # Build deduplicated candidate queue: optional env override -> cached winner -> rolling aliases
    models_to_try: List[str] = []
    for candidate in ([env_override] if env_override else []) + ([_CACHED_MODELS[compute]] if compute in _CACHED_MODELS else []) + preferred_models:
        if candidate and candidate not in models_to_try:
            models_to_try.append(candidate)

    # Trim scraped context to keep input token count lean
    trimmed_context = news_text.strip()[:2500] if news_text and news_text.strip() else "Use your own knowledge."

    prompt = f"""
    You are a financial analyst mapping the corporate network for: '{topic}'.

    Rules:
    1. Identify about {companies} relevant companies. {depth_instruction}
    2. For each company give: numeric id, official label, web domain, relative market power (10-100), and a concise 1-2 sentence description.
    3. CRUCIAL: Every company in 'companies' MUST appear at least once in 'relations' (no isolated nodes).
    4. Identify 'ownership', 'partnership', and 'competitor' relations with a short title, strength (1-10), and a concise 1-2 sentence explanation.

    Context:
    {trimmed_context}
    """

    last_exception = None
    tried = set()

    def try_candidates(candidate_list: List[str]) -> NetworkData | None:
        nonlocal last_exception
        for model_name in candidate_list:
            if model_name in tried:
                continue
            tried.add(model_name)
            for attempt in range(2):
                try:
                    result = _call_model(client, model_name, prompt, compute)
                    _CACHED_MODELS[compute] = model_name
                    return result
                except Exception as e:
                    last_exception = e
                    err_str = str(e)
                    # Skip retries immediately on retired/unsupported models (404 / 403 / 400)
                    if any(code in err_str for code in ("404", "NOT_FOUND", "403", "PERMISSION_DENIED", "400")):
                        break
                    time.sleep(1)
        return None

    # Pass 1: Try cached winner and Google's rolling auto-updating aliases
    result = try_candidates(models_to_try)
    if result is not None:
        return result

    # Pass 2: Auto-discover live supported models from the API ranked by lowest token usage
    discovered = _discover_lightest_models(client, compute)
    result = try_candidates(discovered)
    if result is not None:
        return result

    raise last_exception

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/api/health")
def health_check():
    """Quick diagnostic endpoint to verify the backend and API key on Vercel."""
    return {
        "status": "ok",
        "gemini_key_configured": bool(os.environ.get("GEMINI_API_KEY"))
    }

@app.get("/api/network/{topic}", response_model=NetworkData, dependencies=[Depends(check_rate_limit)])
def get_network(topic: str, companies: int = 20, compute: int = 2):
    wiki_context = scrape_wikipedia_context(topic)
    news_context = scrape_google_news(topic)
    combined_context = wiki_context + news_context

    try:
        return extract_network_data(combined_context, topic, companies, compute)
    except ValueError as ve:
        raise HTTPException(status_code=500, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"AI Processing Error: {str(e)}")