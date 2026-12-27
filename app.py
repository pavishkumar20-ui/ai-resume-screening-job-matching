"""AI Resume Screening & Job Matching.

Ranks resumes against a job description using TF-IDF cosine
similarity plus explicit skill coverage, with matched/missing
skills for explainability. Runs offline.
"""
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SKILLS = ["python", "machine learning", "deep learning", "nlp", "rag",
          "langchain", "faiss", "fastapi", "sql", "pandas", "numpy",
          "scikit-learn", "tensorflow", "pytorch", "generative ai", "git"]


def extract_skills(text: str) -> set:
    lowered = text.lower()
    return {s for s in SKILLS if re.search(r"\b" + re.escape(s) + r"\b", lowered)}


def score_resume(resume: str, job: str) -> dict:
    vectors = TfidfVectorizer(stop_words="english").fit_transform([job, resume])
    similarity = float(cosine_similarity(vectors[0], vectors[1])[0][0])
    job_skills, resume_skills = extract_skills(job), extract_skills(resume)
    matched = sorted(job_skills & resume_skills)
    missing = sorted(job_skills - resume_skills)
    coverage = len(matched) / len(job_skills) if job_skills else 0.0
    score = round(100 * (0.6 * similarity + 0.4 * coverage), 1)
    return {"score": score, "matched_skills": matched, "missing_skills": missing}


def rank_candidates(resumes: dict, job: str) -> list:
    ranked = [{"candidate": name, **score_resume(text, job)}
              for name, text in resumes.items()]
    return sorted(ranked, key=lambda r: r["score"], reverse=True)


if __name__ == "__main__":
    job = "AI ML Engineer: Python, machine learning, RAG, LangChain, FAISS, FastAPI, SQL."
    samples = {
        "Candidate A": "Python developer, machine learning, LangChain, RAG, FAISS, FastAPI projects.",
        "Candidate B": "Java developer with SQL and Git experience.",
    }
    for row in rank_candidates(samples, job):
        print(row)
