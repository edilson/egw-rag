import traceback

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from agents.agent import handle_response

router = APIRouter()

class QueryRequest(BaseModel):
    query: str

class QueryResponse(BaseModel):
    query: str
    response: str

@router.post("/generate")
async def query_response(query: QueryRequest):
    try:
        response = await handle_response(query.query)
        return QueryResponse(query=query.query, response=response)
    except Exception as e:
        print(e)
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
