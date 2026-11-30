import logging
import os
from contextlib import asynccontextmanager
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from sqlalchemy import create_engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from database import Base, RequestLog, summary
from model import Bundle, Features, ROOT, SAMPLE, VERSIONS


def create_app(database_url=None):
    bundles = {}

    @asynccontextmanager
    async def lifespan(app):
        engine = create_engine(database_url or os.environ["DATABASE_URL"], pool_pre_ping=True)
        try:
            Base.metadata.create_all(engine)
            for version in VERSIONS:
                bundle = Bundle(ROOT / version)
                if bundle.meta["version"] != version:
                    raise ValueError("Bundle version mismatch")
                bundles[version] = bundle
            app.state.engine = engine
            yield
        finally:
            bundles.clear()
            engine.dispose()

    app = FastAPI(title="ModelServe", lifespan=lifespan)

    def persist(values):
        with Session(app.state.engine) as session, session.begin():
            session.add(RequestLog(**values))

    @app.middleware("http")
    async def record(request: Request, call_next):
        started = perf_counter()
        rid = str(uuid4())
        request.state.request_id = rid
        path = request.url.path
        version = request.query_params.get("version", "v1") if path == "/predict" else None
        error = None
        try:
            response = await call_next(request)
        except Exception as exc:
            logging.exception("Request %s failed", rid)
            error = type(exc).__name__
            response = JSONResponse({"detail": "Internal error"}, status_code=500)
        if response.status_code >= 400 and error is None:
            error = {422: "validation", 404: "missing_resource"}.get(response.status_code, "http_error")
        try:
            await run_in_threadpool(persist, dict(request_id=rid, model_version=version, path=path,
                latency_ms=(perf_counter()-started)*1000, status=response.status_code, error_type=error,
                prediction=getattr(request.state, "prediction", None)))
        except SQLAlchemyError:
            logging.exception("Cannot persist request %s", rid)
            response = JSONResponse({"detail": "Request logging unavailable"}, status_code=503)
        response.headers["X-Request-ID"] = rid
        return response

    @app.post("/predict")
    def predict(features: Features, request: Request, version: str = "v1"):
        if version not in bundles:
            raise HTTPException(404, "Unknown model version")
        probability, label = bundles[version].predict(features)
        request.state.prediction = label
        return dict(probability=probability, label=label, model_version=version, request_id=request.state.request_id)

    @app.get("/health")
    def health():
        return {"alive": True}

    @app.get("/ready")
    def ready():
        for version in VERSIONS:
            probability, _ = bundles[version].predict(Features(**SAMPLE))
            if not 0 <= probability <= 1:
                raise HTTPException(503, "Invalid smoke prediction")
        return {"ready": True}

    @app.get("/models")
    def models():
        return {"versions": list(bundles)}

    @app.get("/metrics/summary")
    def metrics():
        with Session(app.state.engine) as session:
            return summary(session)

    return app


app = create_app()
