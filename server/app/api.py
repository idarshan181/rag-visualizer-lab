from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.exceptions import HTTPException

from app.ports import StoreUnavailable
from app.service import RagService, ServiceError


class ProcessIn(BaseModel):
    text: str
    chunk_size: int = 300
    chunk_overlap: int = 50  # the defaults live here only; ranges are checked by the service, which owns the messages


class SearchIn(BaseModel):
    query: str
    top_k: int = 3


class AnswerIn(BaseModel):
    query: str
    chunk_ids: list[int]


def create_app(service: RagService, viz_dir: Path) -> FastAPI:
    # No /docs or /openapi.json: they are not in the contract and would shadow viz files.
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.exception_handler(ServiceError)
    def service_error(_: Request, e: ServiceError):
        return JSONResponse({"error": e.message}, status_code=e.status)

    @app.exception_handler(StoreUnavailable)
    def db_down(_: Request, e: StoreUnavailable):
        return JSONResponse({"error": "The database is not reachable. Start Postgres and try again."}, status_code=503)

    @app.exception_handler(RequestValidationError)
    def bad_body(_: Request, e: RequestValidationError):
        first = e.errors()[0]
        loc = first["loc"][1:]  # loc[0] is "body"
        if first["type"] == "json_invalid" or not all(isinstance(p, str) for p in loc):  # loc is a char offset then
            field, reason = "body", "not valid JSON"
        else:
            field, reason = ".".join(loc) or "body", first["msg"]
        return JSONResponse({"error": f"Request body is not valid: {field}: {reason}"}, status_code=400)

    @app.exception_handler(HTTPException)
    def http_error(request: Request, e: HTTPException):
        msg = f"No such route: {request.method} {request.url.path}." if e.status_code == 404 else e.detail
        return JSONResponse({"error": msg}, status_code=e.status_code)

    @app.exception_handler(Exception)
    def unexpected(_: Request, e: Exception):
        # Starlette re-raises after this handler, so uvicorn logs the traceback; the client sees only this message.
        return JSONResponse({"error": "Something went wrong on the server. Check the app logs."}, status_code=500)

    @app.get("/api/health")
    def health():
        return service.health()

    @app.post("/api/process")
    def process(body: ProcessIn):
        return service.process(body.text, body.chunk_size, body.chunk_overlap)

    @app.post("/api/search")
    def search(body: SearchIn):
        return service.search(body.query, body.top_k)

    @app.post("/api/answer")
    def answer(body: AnswerIn):
        return service.answer(body.query, body.chunk_ids)

    @app.get("/api/stats")
    def stats():
        return service.stats()

    @app.get("/api/document")
    def document():
        return service.document() or Response(status_code=204)

    @app.delete("/api/reset")
    def reset():
        return service.reset()

    # Mounted last so /api routes win.
    app.mount("/", StaticFiles(directory=viz_dir, html=True), name="viz")
    return app
