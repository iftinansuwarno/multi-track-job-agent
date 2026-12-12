import os
import json
import time
import requests
from datetime import datetime
from typing import Optional
from pydantic import BaseModel
from google import genai
from google.genai.errors import APIError

SERPER_API_KEY = os.environ["SERPER_API_KEY"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]

client = genai.Client(api_key=GEMINI_API_KEY)


class JobEvaluation(BaseModel):
    is_relevant_job_posting: bool
    matched_track: str
    fit_score: int
    why_it_fits: str
    tailored_resume_hook: str


def search_jobs(query: str) -> list[dict]:
    url = "https://google.serper.dev/search"
    headers = {
        "X-API-KEY": SERPER_API_KEY,
        "Content-Type": "application/json",
    }
    payload = {"q": query, "num": 4, "tbs": "qdr:w"}
    resp = requests.post(url, headers=headers, json=payload, timeout=20)
    resp.raise_for_status()
    return resp.json().get("organic", [])


def evaluate_job(job: dict, track: dict, profile: dict) -> Optional[JobEvaluation]:
    prompt = f"""
    You are a strict career matcher evaluating a search result for {profile['candidate_name']}.
    Experience Level: {profile['experience_years']}
    Work Authorization: {', '.join(profile['work_authorization'])}
    STRICT EXCLUSIONS: {', '.join(profile['excluded_locations_and_levels'])}

    Candidate Track: {track['name']}
    Candidate Core Strengths: {track['core_strengths']}

    Search Result:
    Title: {job.get('title', '')}
    Link: {job.get('link', '')}
    Snippet: {job.get('snippet', '')}

    STRICT FILTERING RULES (Must follow):
    1. If the job title or snippet indicates a Manager, Senior Manager, Director, Head of, or VP role, set fit_score to 0 and is_relevant_job_posting to false.
    2. If the job is located in the United States, set fit_score to 0 and is_relevant_job_posting to false UNLESS the employer is an NGO, non-profit, the World Bank, or the Asian Development Bank (ADB).
    3. Prioritize roles in the Netherlands, Indonesia, or eligible international organizations (NGO, World Bank, ADB).
    4. Score fit from 0 to 100 based on overlap with her 3-5 years of experience and core strengths.
    5. Write a concise 1-sentence reason why it fits.
    6. Write a 1-sentence tailored resume hook connecting her experience to this role.
    """

    max_retries = 3
    for attempt in range(1, max_retries + 1):
        # Jeda dasar 5 detik agar aman dari batas RPM Free Tier
        time.sleep(5)
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": JobEvaluation,
                },
            )
            return JobEvaluation.model_validate_json(response.text)
        except APIError as e:
            print(f"Warning: Gemini APIError on attempt {attempt}/{max_retries} for '{job.get('title', '')}': {e}")
            if attempt < max_retries:
                backoff = attempt * 8
                print(f"Retrying in {backoff}s...")
                time.sleep(backoff)
            else:
                print("Skipping this item after max retries.")
                return None


def main():
    with open("profile_tracks.json", "r", encoding="utf-8") as f:
        profile = json.load(f)

    seen_links = set()
    seen_titles = set()
    shortlist = []

    for track in profile["tracks"]:
        for query in track["search_queries"]:
            results = search_jobs(query)
            for item in results:
                link = item.get("link", "")
                title = item.get("title", "Untitled Role").strip()
                title_key = title.lower()

                if not link or link in seen_links or title_key in seen_titles:
                    continue
                seen_links.add(link)
                seen_titles.add(title_key)

                evaluation = evaluate_job(item, track, profile)
                if evaluation and evaluation.is_relevant_job_posting and evaluation.fit_score >= 70:
                    shortlist.append({
                        "title": title,
                        "link": link,
                        "track": evaluation.matched_track,
                        "score": evaluation.fit_score,
                        "reason": evaluation.why_it_fits,
                        "hook": evaluation.tailored_resume_hook,
                    })

    shortlist.sort(key=lambda x: x["score"], reverse=True)

    today = datetime.now().strftime("%Y-%m-%d")
    lines = [f"# 🎯 Daily Job Matches ({today})\n"]

    if not shortlist:
        lines.append("No high-match postings found in this run. Try broadening search queries.\n")
    else:
        for idx, job in enumerate(shortlist, 1):
            lines.extend([
                f"### {idx}. [{job['title']}]({job['link']}) — **{job['score']}/100**",
                f"- **Track:** {job['track']}",
                f"- **Why it fits:** {job['reason']}",
                f"- **Resume hook:** _{job['hook']}_\n",
            ])

    report = "\n".join(lines)
    with open("daily_matches.md", "w", encoding="utf-8") as f:
        f.write(report)

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as sf:
            sf.write(report)

    print(f"Done! Found {len(shortlist)} matching jobs.")


if __name__ == "__main__":
    main()
