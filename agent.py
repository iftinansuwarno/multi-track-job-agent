import os
import json
import requests
from datetime import datetime
from pydantic import BaseModel
from google import genai

# 1. Konfigurasi API Key (diambil dari GitHub Secrets / Environment Variables)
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
    # tbs="qdr:w" membatasi hasil pencarian hanya 1 minggu terakhir agar selalu fresh
    payload = {"q": query, "num": 5, "tbs": "qdr:w"}
    resp = requests.post(url, headers=headers, json=payload, timeout=20)
    resp.raise_for_status()
    return resp.json().get("organic", [])


def evaluate_job(job: dict, track: dict, profile: dict) -> JobEvaluation:
    prompt = f"""
    You are an expert career matcher evaluating a search result for {profile['candidate_name']}.
    Target Locations: {', '.join(profile['target_locations'])}
    Candidate Track: {track['name']}
    Candidate Core Strengths: {track['core_strengths']}

    Search Result:
    Title: {job.get('title', '')}
    Link: {job.get('link', '')}
    Snippet: {job.get('snippet', '')}

    Tasks:
    1. Determine if this is an actual open job posting (not a generic blog or login wall).
    2. Score fit from 0 to 100 based on overlap with the candidate's strengths and target locations.
    3. Write a concise 1-sentence reason why it fits (or what is missing).
    4. Write a 1-sentence tailored resume hook connecting her experience to this role.
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": JobEvaluation,
        },
    )
    return JobEvaluation.model_validate_json(response.text)


def main():
    with open("profile_tracks.json", "r", encoding="utf-8") as f:
        profile = json.load(f)

    seen_links = set()
    shortlist = []

    for track in profile["tracks"]:
        for query in track["search_queries"]:
            results = search_jobs(query)
            for item in results:
                link = item.get("link", "")
                if not link or link in seen_links:
                    continue
                seen_links.add(link)

                evaluation = evaluate_job(item, track, profile)
                if evaluation.is_relevant_job_posting and evaluation.fit_score >= 70:
                    shortlist.append({
                        "title": item.get("title", "Untitled Role"),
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

    # Tampilkan juga langsung di GitHub Actions Job Summary
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as sf:
            sf.write(report)

    print(f"Done! Found {len(shortlist)} matching jobs.")


if __name__ == "__main__":
    main()
