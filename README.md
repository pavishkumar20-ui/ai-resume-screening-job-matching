# AI Resume Screening & Job Matching

Screens resumes against a job description and ranks candidates by match score, showing matched and missing skills so the result is explainable.

## How it works
1. Extract text from resume PDFs.
2. Detect known skills in the resume and the job description.
3. Compute TF-IDF cosine similarity between resume and job text.
4. Combine similarity with skill coverage into a 0-100 match score.
5. Rank candidates and report matched / missing skills.

## Tech stack
Python, scikit-learn (TF-IDF), pypdf, FastAPI (optional API layer)

## Run
```bash
pip install -r requirements.txt
python app.py
```
The demo scores sample resumes against a sample AI/ML job description.

## Features
- Skill extraction with an editable skill vocabulary
- Explainable scoring: matched and missing skills per candidate
- Works offline, no API key needed

Author: Pavish Kumar - B.Sc AI/ML 2027, Chennai
