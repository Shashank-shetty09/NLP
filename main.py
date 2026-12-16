import os
import re
from functools import lru_cache
from typing import Any

import asyncio
import httpx
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

load_dotenv()
TMDB_TOKEN = os.getenv("TMDB_READ_ACCESS_TOKEN", "").strip()
MODEL_NAME = "VADER (lightweight lexicon sentiment)"
TMDB_BASE = "https://api.themoviedb.org/3"
TMDB_HEADERS = {"Authorization": f"Bearer {TMDB_TOKEN}", "accept": "application/json"}

app = FastAPI(title="Movie Theme Rating API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

ASPECTS: dict[str, list[str]] = {
    "Acting": ["acting", "actor", "actress", "performance", "cast", "portrayal", "chemistry", "dialogue delivery"],
    "Story & screenplay": ["story", "plot", "screenplay", "script", "writing", "dialogue", "pacing", "narrative", "twist"],
    "Music & songs": ["song", "songs", "music", "soundtrack", "composer", "melody", "album", "lyrics"],
    "Background score": ["background score", "background music", "score", "theme music", "orchestration", "musical score"],
    "Cinematography & visuals": ["cinematography", "visuals", "visual effects", "vfx", "camera work", "color grading", "framing", "shots"],
    "Sound design": ["sound design", "sound effects", "audio", "mixing", "sound mixing", "surround sound"],
    "Direction": ["direction", "director", "directing", "filmmaking", "execution"],
    "Editing": ["editing", "editor", "cuts", "transitions", "pacing"],
    "Emotional impact": ["emotional", "emotion", "moving", "heartbreaking", "touching", "impact", "powerful", "inspiring"],
    "Characters": ["character", "characters", "character development", "arc", "protagonist", "villain", "antagonist"],
    "Action & choreography": ["action", "fight", "fights", "stunt", "stunts", "choreography", "chase sequence"],
    "Production design": ["production design", "sets", "set design", "costume", "costumes", "props", "worldbuilding"],
}

@lru_cache(maxsize=1)
def get_sentiment_model():
    # Lightweight, fast sentiment analyser (no large model download).
    return SentimentIntensityAnalyzer()

async def tmdb_get(path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    if not TMDB_TOKEN or TMDB_TOKEN == "put_your_tmdb_api_read_access_token_here":
        raise HTTPException(status_code=503, detail="TMDB token missing. Copy .env.example to .env and add your API Read Access Token.")
    try:
        async with httpx.AsyncClient(timeout=20) as client:
            response = await client.get(f"{TMDB_BASE}{path}", headers=TMDB_HEADERS, params=params or {})
        if response.status_code == 401:
            raise HTTPException(status_code=503, detail="TMDB rejected the token. Check backend/.env.")
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        raise HTTPException(status_code=502, detail=f"TMDB API returned HTTP {exc.response.status_code}.")
    except httpx.RequestError:
        raise HTTPException(status_code=502, detail="Could not reach TMDB. Check your internet connection and try again.")

def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return []
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) >= 18]

def aspect_matches(sentence: str, terms: list[str]) -> bool:
    s = sentence.lower()
    return any(re.search(r"(?<!\w)" + re.escape(term.lower()) + r"(?!\w)", s) for term in terms)

SHRINKAGE = 2  # pseudo-mentions of the movie-level baseline blended into every aspect score


MAX_ASPECT_SENTENCES = 120  # cap model work so analysis stays fast


def label_for(score: float) -> str:
    return "mostly positive" if score >= 3.6 else "mostly negative" if score <= 2.4 else "mixed"


def classify(texts: list[str]) -> list[tuple[str, float]]:
    """Fast sentiment for each text -> (label, confidence)."""
    sia = get_sentiment_model()
    out = []
    for t in texts:
        c = sia.polarity_scores(t[:1500])["compound"]  # -1..1
        label = "positive" if c >= 0.05 else "negative" if c <= -0.05 else "neutral"
        out.append((label, min(1.0, abs(c))))
    return out


def pol(label: str) -> int:
    return 1 if label == "positive" else -1 if label == "negative" else 0


def analyze_reviews(reviews: list[dict[str, Any]], tmdb_rating: float | None = None) -> dict[str, Any]:
    # 1) Whole-review sentiment -> movie-level baseline + general excerpts (one batch).
    full = []
    for r in reviews:
        text = re.sub(r"\s+", " ", r.get("content", "") or "").strip()
        if len(text) >= 18:
            full.append((r, text))
    full_preds = classify([t for _, t in full])
    general_excerpts = []
    polarities = []
    for (r, text), (lab, conf) in zip(full, full_preds):
        polarities.append(pol(lab))
        sents = split_sentences(text)
        general_excerpts.append({"sentence": (sents[0] if sents else text)[:300], "sentiment": lab,
                                 "model_confidence": round(conf, 4), "author": r.get("author", "Unknown author"),
                                 "source_url": r.get("url") or ""})
    parts = []
    if polarities:
        parts.append(3 + 2 * (sum(polarities) / len(polarities)))
    if tmdb_rating:
        parts.append(max(1.0, min(5.0, tmdb_rating / 2)))
    baseline = sum(parts) / len(parts) if parts else 3.0

    # 2) Aspect sentences, classified in one batch.
    pending = []  # (aspect, sentence, author, url)
    for r in reviews:
        for sentence in split_sentences(r.get("content", "") or ""):
            for aspect, terms in ASPECTS.items():
                if aspect_matches(sentence, terms):
                    pending.append((aspect, sentence, r.get("author", "Unknown author"), r.get("url") or ""))
    pending = pending[:MAX_ASPECT_SENTENCES]
    preds = classify([p[1] for p in pending])
    aspect_evidence: dict[str, list[dict[str, Any]]] = {name: [] for name in ASPECTS}
    for (aspect, sentence, author, url), (lab, conf) in zip(pending, preds):
        aspect_evidence[aspect].append({"sentence": sentence, "sentiment": lab, "model_confidence": round(conf, 4),
                                        "author": author, "source_url": url})

    # 3) Every aspect gets a score.
    result_aspects = []
    for name, evidence in aspect_evidence.items():
        n = len(evidence)
        if n == 0:
            score = round(baseline, 1)
            result_aspects.append({"name": name, "score": score, "label": label_for(score), "basis": "estimated",
                                   "evidence": general_excerpts[:3],
                                   "note": "No review discusses this aspect directly. The rating is estimated from overall review sentiment and the TMDB rating; the excerpts are general reviews of the movie."})
            continue
        direct = 3 + 2 * (sum(pol(e["sentiment"]) for e in evidence) / n)
        score = round((n * direct + SHRINKAGE * baseline) / (n + SHRINKAGE), 1)
        result_aspects.append({"name": name, "score": score, "label": label_for(score), "basis": "direct",
                               "evidence": evidence[:5],
                               "note": "Estimated from matched review sentences with a general sentiment model, blended slightly with the movie's overall sentiment. Not an objective quality measure."})
    return {
        "aspect_ratings": result_aspects,
        "method": "Keyword-matched aspect sentences + pretrained sentiment classifier, with overall-sentiment fallback for unmentioned aspects",
        "limitations": [
            "Aspect matching uses a keyword list and may miss indirect mentions.",
            "The sentiment engine is a general lightweight lexicon model, not trained on movie aspects.",
            "Aspects marked Estimated had no direct mention and are inferred from overall sentiment.",
            "Scores describe review sentiment, not objective film quality."
        ]
    }

@app.on_event("startup")
def warm():
    get_sentiment_model()  # load once at start so the first search is fast

@app.get("/api/health")
def health():
    return {"status": "ok", "tmdb_configured": bool(TMDB_TOKEN and "put_your" not in TMDB_TOKEN), "sentiment_model": MODEL_NAME}

@app.get("/api/search")
async def search_movies(q: str = Query(min_length=1, max_length=100)):
    data = await tmdb_get("/search/movie", {"query": q, "include_adult": "false", "language": "en-US", "page": 1})
    return {"results": [{
        "id": m["id"], "title": m.get("title"), "original_title": m.get("original_title"),
        "release_date": m.get("release_date", ""), "overview": m.get("overview", ""),
        "poster_url": f"https://image.tmdb.org/t/p/w500{m['poster_path']}" if m.get("poster_path") else None,
        "tmdb_rating": m.get("vote_average"), "tmdb_vote_count": m.get("vote_count"),
        "source_url": f"https://www.themoviedb.org/movie/{m['id']}"
    } for m in data.get("results", [])[:10]]}

@app.get("/api/movie/{movie_id}")
async def movie_details(movie_id: int):
    movie, credits, reviews_data = await asyncio.gather(
        tmdb_get(f"/movie/{movie_id}", {"language": "en-US"}),
        tmdb_get(f"/movie/{movie_id}/credits", {"language": "en-US"}),
        tmdb_get(f"/movie/{movie_id}/reviews", {"language": "en-US", "page": 1}))
    reviews = reviews_data.get("results", [])
    analysis = await run_in_threadpool(analyze_reviews, reviews, movie.get("vote_average"))
    return {
        "movie": {
            "id": movie.get("id"), "title": movie.get("title"), "overview": movie.get("overview"),
            "release_date": movie.get("release_date"), "genres": [g["name"] for g in movie.get("genres", [])],
            "runtime": movie.get("runtime"), "poster_url": f"https://image.tmdb.org/t/p/w500{movie['poster_path']}" if movie.get("poster_path") else None,
            "tmdb_rating": movie.get("vote_average"), "tmdb_vote_count": movie.get("vote_count"),
            "director": next((p["name"] for p in credits.get("crew", []) if p.get("job") == "Director"), None),
            "cast": [p["name"] for p in credits.get("cast", [])[:8]],
            "source_url": f"https://www.themoviedb.org/movie/{movie_id}"
        },
        "analysis": analysis,
        "reviews_source": "TMDB user reviews",
        "reviews_page_url": f"https://www.themoviedb.org/movie/{movie_id}/reviews",
        "attribution": "This product uses the TMDB API but is not endorsed or certified by TMDB."
    }

class CompareRequest(BaseModel):
    movie_ids: list[int] = Field(min_length=2, max_length=3)

@app.post("/api/compare")
async def compare_movies(payload: CompareRequest):
    # Reuses the exact same analysis route so comparisons use consistent methodology.
    out = []
    for movie_id in payload.movie_ids:
        movie, reviews_data = await asyncio.gather(
            tmdb_get(f"/movie/{movie_id}", {"language": "en-US"}),
            tmdb_get(f"/movie/{movie_id}/reviews", {"language": "en-US", "page": 1}))
        analysis = await run_in_threadpool(analyze_reviews, reviews_data.get("results", []), movie.get("vote_average"))
        out.append({"id": movie_id, "title": movie.get("title"), "analysis": analysis})
    return {"movies": out, "note": "Aspects marked estimated were not directly discussed in reviews and are inferred from overall sentiment."}


FRONTEND = os.path.join(os.path.dirname(__file__), "..", "frontend", "index.html")

@app.get("/")
def home():
    return FileResponse(FRONTEND)
