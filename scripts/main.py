from fastapi import FastAPI
from pydantic import BaseModel
from scripts.recommendation_pipeline import recommend_assessments

app = FastAPI()

class QueryRequest(BaseModel):
    query: str

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/recommend")
def recommend(req: QueryRequest):
    results = recommend_assessments(req.query)
    return {"recommended_assessments": results}
