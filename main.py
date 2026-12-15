import os
import re
import time
import hmac
import hashlib
import secrets
import urllib.parse
import datetime
import email
import email.policy
import imaplib
import json
import smtplib
import ssl
import uuid
from email.message import EmailMessage
from email.utils import parseaddr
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


# =============================================================================
# VERCEL CRON GDPR MAIL BOT (Stateless, 100% Built-In Python, Zero Extra Deps)
# =============================================================================

_GDPR_SIMPLELOGIN_DOMAINS = (
    "simplelogin.co",
    "simplelogin.com",
    "simplelogin.fr",
    "aleeas.com",
    "slmail.me",
    "passmail.net",
    "passinbox.com",
    "passfwd.com",
    "8alias.com",
    "dralias.com",
    "silomails.com",
)

_GDPR_DUTCH_KEYWORDS = (
    "inzage", "verwijder", "verwijdering", "wissen", "gegevens", "persoonsgegevens",
    "rectificatie", "bezwaar", "avg", "gegevensbescherming", "geachte", "hallo",
    "beste", "graag", "mijn data", "privacybeleid", "verzoek", "vergetelheid",
)

_GDPR_INTENT_PATTERNS = {
    "access": [
        r"\baccess\b", r"\bdsar\b", r"\bsar\b", r"\bcopy of my data\b",
        r"\bexport\b", r"\bportability\b", r"\bwhat data\b", r"\barticle 15\b",
        r"\bart\.?\s*15\b", r"\binzage\b", r"\bopvragen\b", r"\bwelke gegevens\b",
        r"\bkopie van mijn gegevens\b", r"\bgegevensoverdraagbaarheid\b",
    ],
    "erasure": [
        r"\bdelete\b", r"\berase\b", r"\berasure\b", r"\bremove my data\b",
        r"\bforgotten\b", r"\barticle 17\b", r"\bart\.?\s*17\b",
        r"\bverwijder\w*\b", r"\bwissen\b", r"\bvergetelheid\b", r"\bvergeten worden\b",
    ],
    "rectification": [
        r"\brectif\w*\b", r"\bcorrect\w*\b", r"\binaccura\w*\b", r"\bwrong info\b",
        r"\bfalse\b", r"\bhallucinat\w*\b", r"\barticle 16\b", r"\bart\.?\s*16\b",
        r"\bverbeter\w*\b", r"\bonjuist\w*\b", r"\bfoutieve\b",
    ],
    "objection": [
        r"\bobject\w*\b", r"\brestrict\w*\b", r"\bopt[\s-]*out\b", r"\bstop processing\b",
        r"\bwithdraw consent\b", r"\barticle 18\b", r"\barticle 21\b",
        r"\bbezwaar\b", r"\bbeperking\b", r"\bintrekken\b",
    ],
}


def _gdpr_detect_language(text: str) -> str:
    lower = text.lower()
    dutch_hits = sum(
        1 for word in _GDPR_DUTCH_KEYWORDS if re.search(rf"\b{re.escape(word)}\b", lower)
    )
    return "nl" if dutch_hits >= 2 else "en"


def _gdpr_classify_intents(subject: str, body: str) -> List[str]:
    combined = f"{subject}\n{body}".lower()
    matched = [
        intent
        for intent, patterns in _GDPR_INTENT_PATTERNS.items()
        if any(re.search(pattern, combined) for pattern in patterns)
    ]
    return matched if matched else ["general"]


def _gdpr_extract_body(msg: email.message.EmailMessage) -> str:
    try:
        if msg.is_multipart():
            for part in msg.walk():
                ctype = part.get_content_type()
                disp = str(part.get("Content-Disposition") or "")
                if ctype == "text/plain" and "attachment" not in disp.lower():
                    return str(part.get_content()).strip()
            for part in msg.walk():
                if part.get_content_type() == "text/html":
                    return re.sub(r"<[^>]+>", " ", str(part.get_content())).strip()
            return ""
        content = str(msg.get_content())
        if msg.get_content_type() == "text/html":
            return re.sub(r"<[^>]+>", " ", content).strip()
        return content.strip()
    except Exception:
        return ""


def _gdpr_is_addressed_to_alias(msg: email.message.EmailMessage, alias: str) -> bool:
    for header in ("To", "Cc", "Delivered-To", "X-Original-To", "X-SimpleLogin-Original-To"):
        for val in msg.get_all(header, []):
            if alias in val.lower():
                return True
    return False


def _gdpr_is_automated(msg: email.message.EmailMessage) -> bool:
    auto_submitted = (msg.get("Auto-Submitted") or "").lower().strip()
    if auto_submitted and auto_submitted != "no":
        return True
    if (msg.get("Precedence") or "").lower().strip() in ("bulk", "junk", "list", "auto_reply"):
        return True
    if msg.get("List-Unsubscribe"):
        return True
    _, sender_addr = parseaddr(msg.get("From", ""))
    return any(
        token in sender_addr.lower()
        for token in ("mailer-daemon", "postmaster", "no-reply", "noreply", "donotreply")
    )


def _gdpr_resolve_reply_addr(msg: email.message.EmailMessage) -> tuple[str, bool]:
    raw_reply = msg.get("Reply-To") or msg.get("From") or ""
    _, addr = parseaddr(raw_reply)
    addr = addr.strip()
    domain = addr.split("@")[-1].lower() if "@" in addr else ""
    is_masked = any(domain == d or domain.endswith("." + d) for d in _GDPR_SIMPLELOGIN_DOMAINS)
    return addr, is_masked


def _gdpr_build_report(reference_id: str, intents: List[str], language: str, subject: str, alias: str) -> str:
    report = {
        "document_type": "GDPR Data Subject Request Fulfillment Report",
        "reference_id": reference_id,
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "response_language": language,
        "request_categories_detected": intents,
        "original_subject": subject,
        "data_controller": {
            "application": "CorpTangle",
            "website": "https://corptangle.vercel.app/",
            "privacy_policy": "https://corptangle.vercel.app/privacy.html",
            "maintainer": "Mastkasin",
            "privacy_contact_alias": alias,
        },
        "data_inventory_findings": {
            "user_accounts_stored": 0,
            "persistent_database_records": 0,
            "saved_search_history_records": 0,
            "cookies_or_browser_storage_used": False,
            "analytics_or_ad_trackers_used": False,
            "third_party_browser_requests": False,
        },
        "transient_technical_processing": {
            "rate_limiting": (
                "Visitor IP addresses are processed strictly in volatile server RAM as "
                "one-way HMAC-SHA256 hashes with a random 24-hour rotating salt. Plaintext "
                "IPs are never stored and hashes expire automatically every 24 hours."
            ),
            "gdpr_article_11_notice": (
                "Under GDPR Article 11(2) and 12(2), CorpTangle does not maintain user "
                "accounts or link email addresses to web sessions, so we cannot identify "
                "individual visitors after a session ends and do not request extra ID."
            ),
            "hosting_infrastructure": (
                "Serverless functions execute in Frankfurt, Germany (Vercel EU region fra1) "
                "under Vercel's GDPR DPA."
            ),
        },
        "supervisory_authority": {
            "name": "Belgian Data Protection Authority (Gegevensbeschermingsautoriteit / APD)",
            "address": "Drukpersstraat 35, 1000 Brussels, Belgium",
            "website": "https://www.dataprotectionauthority.be",
        },
    }
    return json.dumps(report, indent=2, ensure_ascii=False)


def _gdpr_build_reply_text(reference_id: str, intents: List[str], language: str) -> str:
    if language == "nl":
        lines = [
            "Beste,",
            "",
            f"Hartelijk dank voor uw privacyverzoek met betrekking tot CorpTangle (https://corptangle.vercel.app/). "
            f"Uw verzoek is geregistreerd onder referentie {reference_id}.",
            "",
            "--- OVERZICHT VAN UW VERZOEK ---",
        ]
        if "access" in intents:
            lines.append(
                "• Recht van inzage / overdraagbaarheid (Art. 15 & 20 AVG): CorpTangle gebruikt geen accounts, "
                "geen database en geen opgeslagen zoekgeschiedenis (0 opgeslagen persoonsgegevens). "
                "In de bijlage vindt u het officiële overzicht (corptangle_gdpr_report.json)."
            )
        if "erasure" in intents:
            lines.append(
                "• Recht op gegevenswissing (Art. 17 AVG): Er zijn geen opgeslagen profielen of zoekopdrachten "
                "om te verwijderen. Tijdelijke eenrichtingshashes (HMAC-SHA256) in werkgeheugen voor rate-limiting "
                "vervallen automatisch binnen 24 uur."
            )
        if "rectification" in intents:
            lines.append(
                "• Recht op rectificatie (Art. 16 AVG): Netwerken worden live door AI gegenereerd uit openbare "
                "bronnen (zoals Wikipedia) en niet opgeslagen. Onjuistheden in Wikipedia kunnen rechtstreeks "
                "op Wikipedia worden aangepast."
            )
        if "objection" in intents:
            lines.append(
                "• Recht van bezwaar / beperking (Art. 18 & 21 AVG): CorpTangle plaatst geen cookies, voert geen "
                "tracking uit en proxyt externe aanvragen server-side in Frankfurt (EU)."
            )
        if "general" in intents:
            lines.append(
                "• Privacy-informatie (Art. 13 AVG): CorpTangle is 100% cookie-vrij, gebruikt geen browseropslag "
                "en geen analytics. Alle verwerking verloopt via EU-regio Frankfurt (fra1)."
            )
        lines.extend([
            "",
            "--- TOELICHTING (ART. 11(2) AVG) ---",
            "Omdat CorpTangle geen accounts of IP-logs opslaat, kunnen wij uw e-mailadres niet koppelen aan "
            "eerdere websitebezoeken. U hoeft geen extra identificatiegegevens op te sturen.",
            "",
            "Volledig privacybeleid: https://corptangle.vercel.app/privacy.html",
            "Heeft u nog een specifieke vraag? Beantwoord deze e-mail gerust voor persoonlijke opvolging.",
            "",
            "U heeft steeds het recht een klacht in te dienen bij de Belgische Gegevensbeschermingsautoriteit "
            "(GBA/APD), Drukpersstraat 35, 1000 Brussel (https://www.dataprotectionauthority.be).",
            "",
            "Met vriendelijke groet,",
            "Mastkasin — CorpTangle Privacy Support",
        ])
        return "\n".join(lines)

    lines = [
        "Hello,",
        "",
        f"Thank you for contacting CorpTangle (https://corptangle.vercel.app/) regarding your privacy rights. "
        f"Your request has been logged under reference ID {reference_id}.",
        "",
        "--- SUMMARY OF YOUR REQUEST ---",
    ]
    if "access" in intents:
        lines.append(
            "• Right of Access & Portability (GDPR Arts. 15 & 20): CorpTangle has no user accounts, no database, "
            "and no stored search history (0 persistent personal data records). Attached is your machine-readable "
            "confirmation report (corptangle_gdpr_report.json)."
        )
    if "erasure" in intents:
        lines.append(
            "• Right to Erasure (GDPR Art. 17): No stored profile or search history exists to erase. Temporary "
            "one-way cryptographic hashes (HMAC-SHA256) used in RAM for anti-spam rate limiting expire automatically every 24 hours."
        )
    if "rectification" in intents:
        lines.append(
            "• Right to Rectification (GDPR Art. 16): Networks are synthesized dynamically on demand by AI from "
            "public sources (such as Wikipedia) and are not saved in any database."
        )
    if "objection" in intents:
        lines.append(
            "• Right to Object & Restriction (GDPR Arts. 18 & 21): CorpTangle sets zero cookies, performs zero "
            "analytics/profiling, and proxies logos/Wikipedia server-side in Frankfurt (EU)."
        )
    if "general" in intents:
        lines.append(
            "• Privacy Information (GDPR Art. 13): CorpTangle is 100% cookie-free, uses no localStorage/sessionStorage, "
            "and runs serverless processing in Frankfurt, Germany (EU region fra1)."
        )
    lines.extend([
        "",
        "--- IDENTIFICATION NOTICE (GDPR ART. 11(2)) ---",
        "Because CorpTangle keeps no user accounts or plaintext IP logs, we cannot link your email address "
        "to past website visits and do not ask for extra personal ID.",
        "",
        "Full Privacy Policy: https://corptangle.vercel.app/privacy.html",
        "If you need a personal follow-up beyond this automated report, simply reply to this email.",
        "",
        "You also have the right to lodge a complaint with the Belgian Data Protection Authority (GBA/APD), "
        "Drukpersstraat 35, 1000 Brussels, Belgium (https://www.dataprotectionauthority.be).",
        "",
        "Best regards,",
        "Mastkasin — CorpTangle Privacy Support",
    ])
    return "\n".join(lines)


def _gdpr_save_imap_draft(imap_conn: imaplib.IMAP4_SSL, reply_msg: EmailMessage) -> bool:
    raw_bytes = reply_msg.as_bytes()
    now_time = imaplib.Time2Internaldate(time.time())
    for folder in ("[Gmail]/Drafts", "Drafts", "INBOX.Drafts"):
        try:
            status, _ = imap_conn.append(folder, "\\Draft", now_time, raw_bytes)
            if status == "OK":
                return True
        except Exception:
            continue
    return False


@app.get("/api/gdpr-cron")
def run_gdpr_mail_cron(request: Request):
    """
    Protected Vercel Cron Job endpoint (runs daily via vercel.json).
    Uses IMAP flags (UNSEEN UNFLAGGED) for stateless duplicate prevention so
    no database or local JSON file is needed on Vercel Serverless Functions.
    """
    # 1. Verify Vercel CRON_SECRET Bearer token so public visitors cannot trigger this route
    cron_secret = os.environ.get("CRON_SECRET", "").strip()
    if not cron_secret:
        raise HTTPException(status_code=503, detail="CRON_SECRET is not configured.")

    auth_header = request.headers.get("authorization", "")
    expected_header = f"Bearer {cron_secret}"
    if not hmac.compare_digest(auth_header, expected_header):
        raise HTTPException(status_code=401, detail="Unauthorized")

    # 2. Load mail settings from Vercel Environment Variables
    email_user = os.environ.get("GDPR_EMAIL_USER", "").strip()
    email_pass = os.environ.get("GDPR_EMAIL_PASSWORD", "").strip()
    if not email_user or not email_pass:
        return {"status": "skipped", "reason": "GDPR_EMAIL_USER or GDPR_EMAIL_PASSWORD not configured."}

    target_alias = os.environ.get("GDPR_TARGET_ALIAS", "corptangle.latrine895@aleeas.com").lower().strip()
    bot_mode = os.environ.get("GDPR_BOT_MODE", "draft").lower().strip()  # "draft" (safe default) or "auto"
    imap_host = os.environ.get("GDPR_IMAP_HOST", "imap.gmail.com").strip()
    imap_port = int(os.environ.get("GDPR_IMAP_PORT", "993"))
    smtp_host = os.environ.get("GDPR_SMTP_HOST", "smtp.gmail.com").strip()
    smtp_port = int(os.environ.get("GDPR_SMTP_PORT", "465"))

    ssl_ctx = ssl.create_default_context()
    handled = 0
    actions: List[dict] = []

    try:
        with imaplib.IMAP4_SSL(imap_host, imap_port, ssl_context=ssl_ctx, timeout=15) as imap:
            imap.login(email_user, email_pass)
            imap.select("INBOX")

            # Only inspect unread & unstarred emails (prevents duplicate replies statelessly)
            status, data = imap.search(None, f'(UNSEEN UNFLAGGED TO "{target_alias}")')
            if status != "OK" or not data or not data[0]:
                status, data = imap.search(None, "(UNSEEN UNFLAGGED)")

            if status != "OK" or not data or not data[0]:
                return {"status": "ok", "mode": bot_mode, "handled": 0, "actions": []}

            # Cap to 10 emails per daily invocation to stay well inside Vercel's 60s maxDuration
            msg_nums = data[0].split()[:10]

            for num in msg_nums:
                res, msg_data = imap.fetch(num, "(BODY.PEEK[])")
                if res != "OK" or not msg_data or not isinstance(msg_data[0], tuple):
                    continue

                incoming = email.message_from_bytes(msg_data[0][1], policy=email.policy.default)

                # Ignore all personal emails not sent to the CorpTangle SimpleLogin alias
                if not _gdpr_is_addressed_to_alias(incoming, target_alias):
                    continue

                if _gdpr_is_automated(incoming):
                    imap.store(num, "+FLAGS", "\\Flagged")
                    continue

                reply_addr, is_masked = _gdpr_resolve_reply_addr(incoming)
                if not reply_addr:
                    continue

                subject = str(incoming.get("Subject") or "Privacy Request").strip()
                body = _gdpr_extract_body(incoming)
                language = _gdpr_detect_language(f"{subject}\n{body}")
                intents = _gdpr_classify_intents(subject, body)
                ref_id = f"CT-GDPR-{datetime.date.today().strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"

                reply_subject = (
                    subject if subject.lower().startswith("re:") else f"Re: {subject} [{ref_id}]"
                )
                reply_text = _gdpr_build_reply_text(ref_id, intents, language)
                report_json = _gdpr_build_report(ref_id, intents, language, subject, target_alias)

                reply = EmailMessage()
                reply["From"] = email_user
                reply["To"] = reply_addr
                reply["Subject"] = reply_subject
                reply["Auto-Submitted"] = "auto-replied"
                if incoming.get("Message-ID"):
                    reply["In-Reply-To"] = incoming.get("Message-ID")
                    reply["References"] = incoming.get("Message-ID")

                reply.set_content(reply_text, subtype="plain", charset="utf-8")
                reply.add_attachment(
                    report_json.encode("utf-8"),
                    maintype="application",
                    subtype="json",
                    filename="corptangle_gdpr_report.json",
                )

                # Safety guard: only auto-send if the reply target is a masked SimpleLogin reverse-alias
                if bot_mode == "auto" and is_masked:
                    with smtplib.SMTP_SSL(smtp_host, smtp_port, context=ssl_ctx, timeout=15) as smtp:
                        smtp.login(email_user, email_pass)
                        smtp.send_message(reply)
                    imap.store(num, "+FLAGS", "(\\Seen \\Flagged)")
                    action_taken = "auto_sent"
                else:
                    saved = _gdpr_save_imap_draft(imap, reply)
                    imap.store(num, "+FLAGS", "\\Flagged")
                    action_taken = "draft_saved" if saved else "draft_failed"

                handled += 1
                actions.append({
                    "reference_id": ref_id,
                    "language": language,
                    "intents": intents,
                    "simplelogin_masked": is_masked,
                    "action": action_taken,
                })

        return {"status": "ok", "mode": bot_mode, "handled": handled, "actions": actions}
    except Exception as exc:
        print(f"GDPR Cron Error: {exc}")
        raise HTTPException(status_code=500, detail="GDPR mail check failed.")