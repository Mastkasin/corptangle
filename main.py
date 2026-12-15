import os
import re
import time
import hmac
import hashlib
import secrets
import urllib.parse
import datetime
from collections import defaultdict
from typing import List, Literal
import feedparser
import requests
from bs4 import BeautifulSoup
from fastapi import FastAPI, HTTPException, Request, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# --- PRIVACY-PRESERVING RATE LIMITING ---
# Visitor IP addresses are never stored in plaintext: they are hashed using a
# daily-rotating cryptographic salt that is discarded automatically every 24 hours.
MAX_REQUESTS_PER_IP = 5      # Max searches per visitor per day
MAX_TOTAL_REQUESTS = 50      # Max searches for the entire app per day

daily_usage = defaultdict(int)
current_day = datetime.date.today()
daily_salt = secrets.token_bytes(32)


def _anonymize_ip(raw_ip: str) -> str:
    return hmac.new(daily_salt, raw_ip.encode("utf-8"), hashlib.sha256).hexdigest()


def check_rate_limit(request: Request):
    global current_day, daily_usage, daily_salt
    today = datetime.date.today()

    if today != current_day:
        current_day = today
        daily_usage.clear()
        daily_salt = secrets.token_bytes(32)

    raw_ip = (
        request.headers.get("x-vercel-forwarded-for")
        or request.headers.get("x-real-ip")
        or request.headers.get("x-forwarded-for")
        or (request.client.host if request.client else "unknown")
    )
    if raw_ip:
        raw_ip = raw_ip.split(",")[0].strip()

    ip_hash = _anonymize_ip(raw_ip)
    total_today = sum(daily_usage.values())

    if total_today >= MAX_TOTAL_REQUESTS:
        raise HTTPException(
            status_code=429,
            detail="The server's daily AI limit has been reached. Please try again tomorrow!"
        )

    if daily_usage[ip_hash] >= MAX_REQUESTS_PER_IP:
        raise HTTPException(
            status_code=429,
            detail="You have reached your personal daily limit. Thanks for testing!"
        )

    daily_usage[ip_hash] += 1


# --- DATA MODELS ---
class NetworkRequest(BaseModel):
    topic: str = Field(min_length=1, max_length=120, description="Company, institution, or industry theme")
    companies: int = Field(default=20, ge=5, le=50)
    compute: int = Field(default=2, ge=1, le=3)


class Company(BaseModel):
    id: int = Field(description="Unique numeric ID for the company")
    label: str = Field(description="The official name of the company")
    domain: str = Field(description="The web domain of the company for fetching logos (e.g., apple.com)")
    size: int = Field(description="Estimated relative market power or size (10 to 100)")
    description: str = Field(description="Short AI description of 1-2 sentences about the company")


class Relation(BaseModel):
    from_id: int = Field(description="ID of the source company")
    to_id: int = Field(description="ID of the target company")
    relation_type: Literal["ownership", "partnership", "competitor"] = Field(description="Type of relationship")
    description: str = Field(description="Short title of the relationship")
    strength: int = Field(description="Intensity of the relationship (1 to 10)")
    details: str = Field(description="Detailed AI explanation of 1-2 sentences")


class NetworkData(BaseModel):
    companies: List[Company]
    relations: List[Relation]


HEADERS = {
    "User-Agent": "CorpTangle/1.0 (+https://corptangle.vercel.app)"
}

DOMAIN_REGEX = re.compile(r"^(?:[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\.)+[a-zA-Z]{2,24}$")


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
            summary = clean_html(entry.get("description", ""))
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
        if data.get("query", {}).get("search"):
            top_title = data["query"]["search"][0]["title"]

            page_url = f"https://en.wikipedia.org/w/api.php?action=query&prop=extracts&exintro&explaintext&titles={urllib.parse.quote(top_title)}&format=json"
            page_resp = requests.get(page_url, headers=HEADERS, timeout=4)

            if page_resp.status_code == 200:
                page_data = page_resp.json()
                pages = page_data.get("query", {}).get("pages", {})
                for _, page_info in pages.items():
                    if "extract" in page_info and page_info["extract"].strip():
                        return f"--- WIKIPEDIA ({top_title}) ---\n{page_info['extract']}\n\n"
    except Exception as e:
        print(f"Wikipedia scrape error: {e}")
    return ""


# In-memory cache so once a working, low-token model is found, we reuse it immediately
_CACHED_MODELS: dict[int, str] = {}

_EXCLUDED_MODEL_KEYWORDS = (
    "tts", "image", "live", "transcribe", "embedding", "aqa",
    "imagen", "veo", "lyria", "robotics", "nano-banana", "omni",
    "gemma", "learnlm", "cyber", "vision"
)


def _extract_version_tuple(model_name: str) -> tuple[int, int]:
    match = re.search(r"gemini-(\d+)(?:\.(\d+))?", model_name)
    if not match:
        return (0, 0)
    return (int(match.group(1)), int(match.group(2) or 0))


def _discover_lightest_models(client: genai.Client, compute: int) -> List[str]:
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

            is_preview = 1 if ("preview" in lower or "exp" in lower) else 0
            candidates.append(((tier, -major, -minor, is_preview), name))

        candidates.sort(key=lambda item: item[0])
        return [name for _, name in candidates[:6]]
    except Exception as e:
        print(f"Model auto-discovery error: {e}")
        return []


def _build_config(model_name: str, compute: int, include_thinking: bool = True) -> types.GenerateContentConfig:
    kwargs = {
        "response_mime_type": "application/json",
        "response_schema": NetworkData,
    }

    if include_thinking and hasattr(types, "ThinkingConfig") and hasattr(types, "ThinkingLevel"):
        lower = model_name.lower()
        supports_minimal = ("flash-lite" in lower or "3-flash" in lower or "3.5-flash" in lower or "3.6-flash" in lower)
        if compute in (1, 2):
            level = types.ThinkingLevel.MINIMAL if supports_minimal else types.ThinkingLevel.LOW
        else:
            level = types.ThinkingLevel.MEDIUM

        kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=level)

    return types.GenerateContentConfig(**kwargs)


def _call_model(client: genai.Client, model_name: str, prompt: str, compute: int) -> NetworkData:
    try:
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=_build_config(model_name, compute, include_thinking=True),
        )
        return NetworkData.model_validate_json(response.text)
    except Exception as e:
        err_msg = str(e).lower()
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
        raise ValueError("GEMINI_API_KEY is not configured on the server.")

    client = genai.Client(api_key=api_key)
    env_override = os.environ.get("GEMINI_MODEL", "").strip()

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

    models_to_try: List[str] = []
    for candidate in ([env_override] if env_override else []) + ([_CACHED_MODELS[compute]] if compute in _CACHED_MODELS else []) + preferred_models:
        if candidate and candidate not in models_to_try:
            models_to_try.append(candidate)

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
            for _ in range(2):
                try:
                    result = _call_model(client, model_name, prompt, compute)
                    _CACHED_MODELS[compute] = model_name
                    return result
                except Exception as e:
                    last_exception = e
                    err_str = str(e)
                    if any(code in err_str for code in ("404", "NOT_FOUND", "403", "PERMISSION_DENIED", "400")):
                        break
                    time.sleep(1)
        return None

    result = try_candidates(models_to_try)
    if result is not None:
        return result

    discovered = _discover_lightest_models(client, compute)
    result = try_candidates(discovered)
    if result is not None:
        return result

    raise last_exception


app = FastAPI()

# Restrict CORS strictly to production origin (plus localhost only outside production)
is_production = os.environ.get("VERCEL_ENV") == "production"
allowed_origins = (
    ["https://corptangle.vercel.app"]
    if is_production
    else ["https://corptangle.vercel.app", "http://localhost:8000", "http://127.0.0.1:8000"]
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


def _generate_monogram_svg(domain: str) -> Response:
    letters = re.sub(r"[^a-zA-Z0-9]", "", domain.split(".")[0])[:2].upper() or "?"
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="128" height="128" viewBox="0 0 128 128">'
        f'<rect width="128" height="128" rx="64" fill="#1e293b"/>'
        f'<text x="50%" y="54%" dominant-baseline="middle" text-anchor="middle" '
        f'fill="#f8fafc" font-family="Segoe UI, sans-serif" font-size="48" font-weight="700">{letters}</text>'
        f'</svg>'
    )
    return Response(
        content=svg,
        media_type="image/svg+xml",
        headers={"Cache-Control": "public, max-age=86400"}
    )


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "gemini_key_configured": bool(os.environ.get("GEMINI_API_KEY"))
    }


@app.get("/api/logo")
def proxy_logo(domain: str):
    """
    Server-side favicon proxy: shields visitor IP addresses and cookies
    from third-party favicon hosts while caching crisp logos at the edge.
    """
    clean_domain = domain.lower().strip()
    if not DOMAIN_REGEX.match(clean_domain) or clean_domain.endswith((".local", ".internal", ".localhost")):
        return _generate_monogram_svg(clean_domain or "co")

    encoded = urllib.parse.quote(clean_domain)
    sources = [
        f"https://www.google.com/s2/favicons?domain={encoded}&sz=128",
        f"https://icon.horse/icon/{encoded}",
    ]

    for url in sources:
        try:
            resp = requests.get(url, headers=HEADERS, timeout=3)
            content_type = resp.headers.get("content-type", "")
            if resp.status_code == 200 and content_type.startswith("image/") and 0 < len(resp.content) < 512_000:
                return Response(
                    content=resp.content,
                    media_type=content_type.split(";")[0],
                    headers={"Cache-Control": "public, max-age=604800"}
                )
        except Exception:
            continue

    return _generate_monogram_svg(clean_domain)


@app.get("/api/wiki")
def proxy_wikipedia(title: str):
    """
    Server-side Wikipedia summary proxy: returns plain-text extracts
    without exposing visitor IP addresses directly to Wikimedia servers.
    """
    clean_title = title.strip()[:120]
    if not clean_title:
        return {"found": False}

    def fetch_summary(page_title: str) -> dict | None:
        url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{urllib.parse.quote(page_title)}"
        r = requests.get(url, headers=HEADERS, timeout=4)
        return r.json() if r.status_code == 200 else None

    try:
        data = fetch_summary(clean_title)
        if not data or data.get("type") == "disambiguation":
            search_url = (
                f"https://en.wikipedia.org/w/api.php?action=query&list=search"
                f"&srsearch={urllib.parse.quote(clean_title + ' company')}&utf8=&format=json"
            )
            sr = requests.get(search_url, headers=HEADERS, timeout=4)
            if sr.status_code == 200:
                hits = sr.json().get("query", {}).get("search", [])
                if hits:
                    data = fetch_summary(hits[0]["title"])

        if data and data.get("type") != "disambiguation" and data.get("extract"):
            resolved_title = data.get("title", clean_title)
            page_url = (
                data.get("content_urls", {}).get("desktop", {}).get("page")
                or f"https://en.wikipedia.org/wiki/{urllib.parse.quote(resolved_title)}"
            )
            return {
                "found": True,
                "title": resolved_title,
                "extract": data["extract"],
                "url": page_url,
            }
    except Exception as e:
        print(f"Wiki proxy error: {e}")

    return {"found": False}


@app.post("/api/network", response_model=NetworkData, dependencies=[Depends(check_rate_limit)])
def create_network(payload: NetworkRequest):
    """
    POST endpoint ensures user search queries are never recorded in URL access logs.
    """
    topic = payload.topic.strip()
    if not topic:
        raise HTTPException(status_code=400, detail="Please enter a topic.")

    wiki_context = scrape_wikipedia_context(topic)
    news_context = scrape_google_news(topic)
    combined_context = wiki_context + news_context

    try:
        return extract_network_data(combined_context, topic, payload.companies, payload.compute)
    except ValueError as ve:
        raise HTTPException(status_code=500, detail=str(ve))
    except Exception as e:
        print(f"AI Processing Error: {e}")
        raise HTTPException(
            status_code=502,
            detail="Unable to generate the network right now. Please try again in a moment."
        )