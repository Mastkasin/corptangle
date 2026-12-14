import os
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

def extract_network_data(news_text: str, topic: str, companies: int = 20, compute: int = 2) -> NetworkData:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not set in Environment Variables!")

    client = genai.Client(api_key=api_key)

    if compute == 1:
        models_to_try = ['gemini-2.5-flash', 'gemini-3-flash-preview']
        depth_instruction = "Keep it strictly to the absolute biggest and most famous key players."
    elif compute == 3:
        models_to_try = ['gemini-2.5-pro', 'gemini-3-flash-preview']
        depth_instruction = "Be extremely detailed! Identify major players, but ALSO obscure subsidiaries and indirect competitors."
    else:
        models_to_try = ['gemini-3-flash-preview', 'gemini-2.5-flash']
        depth_instruction = "Provide a well-balanced and detailed network."

    prompt = f"""
    You are a financial analyst. Analyze the following topic: '{topic}'.
    Below is up-to-date context from Wikipedia/News.
    Use your vast knowledge base to build a corporate network map around this topic.

    Rules:
    1. Identify ABOUT {companies} relevant companies. {depth_instruction}
    2. Estimate their relative market power/size (10-100), their official web domain, and provide a short description.
    3. CRUCIAL: EVERY company in the 'companies' list MUST appear at least once in the 'relations' list. NO isolated/floating companies.
    4. Identify relationships ('ownership', 'partnership', 'competitor') with a clear title, strength (1-10), and a 2-3 sentence explanation.

    Available Context:
    {news_text if news_text.strip() else "USE YOUR OWN EXTENSIVE KNOWLEDGE."}
    """

    max_retries = 2
    last_exception = None

    for model_name in models_to_try:
        for attempt in range(max_retries):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=NetworkData,
                        temperature=0.2,
                    ),
                )
                return NetworkData.model_validate_json(response.text)
            except Exception as e:
                last_exception = e
                time.sleep(1)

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