import os, re, asyncio
from typing import Optional
import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()
TOKEN = os.getenv("TMDB_BEARER_TOKEN", "")
BASE = "https://api.themoviedb.org/3"
IMG = "https://image.tmdb.org/t/p/"
app = FastAPI(title="CINEVERSE AI API", version="1.0.0")
app.add_middleware(
    CORSMiddleware, allow_origins=[os.getenv("FRONTEND_ORIGIN", "http://localhost:5173")],
    allow_credentials=True, allow_methods=["*"], allow_headers=["*"]
)


async def tmdb(path: str, params: dict = None):
    if not TOKEN or TOKEN.startswith("PASTE_"):
        raise HTTPException(
            503,
            "TMDB API is not configured. Check backend/.env"
        )

    headers = {
        "Authorization": f"Bearer {TOKEN}",
        "accept": "application/json"
    }

    last_error = None

    for attempt in range(3):
        try:
            timeout = httpx.Timeout(45.0, connect=20.0)

            async with httpx.AsyncClient(
                timeout=timeout,
                follow_redirects=True,
                trust_env=True
            ) as client:

                response = await client.get(
                    f"{BASE}{path}",
                    headers=headers,
                    params=params or {}
                )

            if response.status_code >= 400:
                raise HTTPException(
                    response.status_code,
                    "TMDB request failed. Check API access."
                )

            return response.json()

        except (
            httpx.ConnectError,
            httpx.ConnectTimeout,
            httpx.ReadTimeout,
            httpx.RemoteProtocolError
        ) as exc:

            last_error = exc

            if attempt < 2:
                await asyncio.sleep(2 * (attempt + 1))

        except httpx.HTTPError as exc:
            raise HTTPException(
                502,
                f"TMDB connection error: {type(exc).__name__}"
            )

    raise HTTPException(
        503,
        f"TMDB unavailable after 3 attempts: {type(last_error).__name__}"
    )


@app.get("/api/health")
async def health():
    return {"status": "ok", "tmdb_configured": bool(TOKEN and not TOKEN.startswith("PASTE_"))}

@app.get("/api/genres")
async def genres():
    data = await tmdb("/genre/movie/list")
    return data.get("genres", [])

@app.get("/api/movies/{category}")
async def movies(category: str, page: int = 1, genre: Optional[int] = None):
    allowed = {"trending": "/trending/movie/week", "popular": "/movie/popular",
               "top-rated": "/movie/top_rated", "upcoming": "/movie/upcoming",
               "now-playing": "/movie/now_playing"}
    if category not in allowed: raise HTTPException(404, "Unknown movie collection")
    params = {"page": max(1, min(page, 500))}
    if genre: params["with_genres"] = genre
    if genre:
        data = await tmdb("/discover/movie", {**params, "sort_by": "popularity.desc"})
    else:
        data = await tmdb(allowed[category], params)
    return data

@app.get("/api/search")
async def search(q: str = Query(min_length=1), page: int = 1):
    return await tmdb("/search/movie", {"query": q, "page": page, "include_adult": "false"})

@app.get("/api/movie/{movie_id}")
async def movie_detail(movie_id: int):
    return await tmdb(f"/movie/{movie_id}", {"append_to_response": "credits,videos,keywords,similar,recommendations"})

def text_features(movie: dict) -> str:
    genres = " ".join(g.get("name", "") for g in movie.get("genres", []))
    keywords = movie.get("keywords", {})
    if isinstance(keywords, dict):
        keywords = " ".join(k.get("name", "") for k in keywords.get("keywords", []))
    elif isinstance(keywords, list):
        keywords = " ".join(k.get("name", "") for k in keywords)
    return " ".join([movie.get("title", ""), movie.get("overview", ""), genres, str(keywords)])

@app.get("/api/recommend/similar/{movie_id}")
async def similar(movie_id: int):
    source = await tmdb(f"/movie/{movie_id}", {"append_to_response": "keywords"})
    genre_ids = [g["id"] for g in source.get("genres", [])]
    candidates = await tmdb("/discover/movie", {
        "sort_by": "popularity.desc", "include_adult": "false",
        "with_genres": ",".join(map(str, genre_ids)) if genre_ids else None,
        "page": 1
    })
    pool = [source] + candidates.get("results", [])
    if len(pool) < 3:
        raise HTTPException(404, "Not enough metadata to calculate similar movies.")
    corpus = [text_features(m) for m in pool]
    matrix = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=12000).fit_transform(corpus)
    scores = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
    ranked = sorted(zip(pool[1:], scores), key=lambda x: x[1], reverse=True)[:12]
    return {"method": "TF-IDF + cosine similarity", "source": source,
            "results": [{"movie": m, "similarity": round(float(s), 4)} for m, s in ranked]}

@app.get("/api/assistant")
async def assistant(q: str = Query(min_length=2)):
    raw = q.strip()
    lower = raw.lower()
    mood_terms = {
        "happy": ["comedy", "family"], "sad": ["drama", "romance"],
        "romantic": ["romance"], "excited": ["action", "adventure"],
        "scared": ["horror", "thriller"], "relaxed": ["family", "comedy"],
        "motivated": ["drama", "history"], "mind-blown": ["science fiction", "mystery"]
    }
    mood = next((k for k in mood_terms if k in lower), None)
    if any(x in lower for x in ["like ", "similar to ", "movies like"]):
        title = re.sub(r"^(.*?)(like|similar to)\s+", "", raw, flags=re.I).strip(" ?.!") 
        found = await tmdb("/search/movie", {"query": title, "include_adult": "false"})
        if found.get("results"):
            mid = found["results"][0]["id"]
            recs = await similar(mid)
            return {"mode": "content_similarity", "message": f"Because you mentioned {found['results'][0]['title']}, these are ranked by metadata similarity.", "results": [x["movie"] for x in recs["results"][:8]]}
    if mood:
        genres = await tmdb("/genre/movie/list")
        names = mood_terms[mood]
        ids = [g["id"] for g in genres["genres"] if g["name"].lower() in names]
        data = await tmdb("/discover/movie", {"with_genres": ",".join(map(str, ids)), "sort_by": "vote_average.desc", "vote_count.gte": 150, "page": 1})
        return {"mode": "mood_metadata_filter", "message": f"Picked highly rated {', '.join(names)} titles for a {mood} mood.", "results": data.get("results", [])[:8]}
    data = await tmdb("/search/movie", {"query": raw, "include_adult": "false"})
    if data.get("results"):
        return {"mode": "tmdb_search", "message": "Here are movie matches for your request.", "results": data["results"][:8]}
    data = await tmdb("/movie/popular", {"page": 1})
    return {"mode": "popular_fallback", "message": "No direct match found; here are popular movies to explore.", "results": data.get("results", [])[:8]}
