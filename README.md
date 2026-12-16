# FrameScore — Interactive AI Movie Theme Rating Platform

A starter full-stack application with a React dashboard, FastAPI backend, TMDB movie/review retrieval, a lightweight VADER sentiment engine, aspect-level evidence, comparison UI, and an evaluation script.

## What this baseline does

1. Searches movie titles via TMDB.
2. Retrieves available movie metadata and first-page user reviews.
3. Splits retrieved review text into sentences and matches sentences to a curated list of themes.
4. Runs a pretrained English sentiment model on matched sentences.
5. Summarizes matched positive/negative sentiment as an **estimated sentiment index**, shows excerpts/source links, and gives every aspect a rating: aspects with no matched evidence are estimated from the movie's overall sentiment and TMDB rating, and labelled "Estimated".
6. Allows comparison of up to three selected movies.

## Important limitations

- This is a baseline, not a trained movie-specific aspect-based sentiment model.
- Aspect detection uses keywords and can miss implicit mentions or assign a sentence to multiple aspects.
- Sentiment model is general-domain and binary. Its scores are not objective quality measurements or a calibrated critic rating.
- If TMDB returns no reviews, aspect ratings fall back to the TMDB rating alone (or a neutral 3.0), all labelled "Estimated".
- The current analysis uses the first page of TMDB reviews only. Expand pagination carefully and respect API limits/terms.
- The evaluation script requires manually labeled examples; the tiny CSV template is illustrative and intentionally insufficient for evaluation.

## Requirements

- Windows 10/11
- Python 3.11 recommended
- Node.js 20 LTS or newer
- TMDB account and API Read Access Token
- Internet connection for API calls and first-time model download

## 1. Get TMDB credentials

1. Create/log in to an account at https://www.themoviedb.org/.
2. Open account settings → API and request developer API access.
3. Copy the **API Read Access Token** (not your password).
4. Read the current terms and attribution requirements: https://developer.themoviedb.org/docs/faq

The backend keeps this token server-side. Never put it in React/Vite environment variables or commit your `.env` file.

## 2. Run (Windows)

Double-click **run.bat**. First time it installs (about 1 minute) and opens Notepad: paste your TMDB token after `TMDB_READ_ACCESS_TOKEN=`, save, close. The browser then opens http://127.0.0.1:8000.

## 3. Evaluate the model

Edit `data/labeled_reviews_template.csv` and add human-checked examples with columns:

- `text`: sentence from a review
- `aspect`: the aspect that the sentence is about
- `gold_sentiment`: `positive` or `negative`

Include varied wording, sarcasm, mixed opinions, and examples from different genres. Keep the evaluation split separate from any training examples. Then run from the backend directory:

```powershell
python evaluate.py
```

At least 20 rows are required by the script; for a useful early evaluation, aim for hundreds of diverse, balanced examples and report per-class metrics. This script evaluates general sentence sentiment only; it does not evaluate aspect extraction. For rigorous results, use a held-out movie-review set and annotate both aspect and sentiment.

## API endpoints

- `GET /api/health`
- `GET /api/search?q=interstellar`
- `GET /api/movie/{tmdb_movie_id}`
- `POST /api/compare` with JSON such as `{"movie_ids":[157336,603]}`

## Data rights and attribution

This project uses TMDB. Add the required notice prominently in your app:

> This product uses the TMDB API but is not endorsed or certified by TMDB.

See https://developer.themoviedb.org/docs/faq and https://www.themoviedb.org/api-terms-of-use. Review text is displayed with source links; review API access and reuse are subject to the source's current terms. Do not scrape IMDb pages. IMDb's downloadable datasets are limited to qualifying personal/non-commercial use under its terms: https://help.imdb.com/article/imdb/general-information/can-i-use-imdb-data-in-my-software/G5JTRESSHJBBHTGX.

## Next model improvements

1. Replace keyword matching with a dedicated ABSA architecture such as a SetFit ABSA pipeline.
2. Build a manually labeled, licensed movie-review dataset with aspect spans and polarity labels.
3. Evaluate aspect extraction and sentiment separately using held-out data, macro-F1, per-aspect metrics, and error analysis.
4. Add source/date/review-count weighting only after documenting the formula and testing for bias.
5. For soundtrack quality itself, consider licensed audio features or soundtrack-specific review data; text sentiment alone cannot directly measure audio.
