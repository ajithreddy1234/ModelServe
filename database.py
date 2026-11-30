from datetime import datetime

from sqlalchemy import DateTime, Float, Integer, String, case, func, select
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class RequestLog(Base):
    __tablename__ = "request_logs"
    request_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    model_version: Mapped[str | None] = mapped_column(String)
    path: Mapped[str] = mapped_column(String)
    latency_ms: Mapped[float] = mapped_column(Float)
    status: Mapped[int] = mapped_column(Integer)
    error_type: Mapped[str | None] = mapped_column(String)
    prediction: Mapped[int | None] = mapped_column(Integer)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


def summary(session):
    # NULL labels on failures are excluded from AVG(prediction).
    log = RequestLog
    query = select(
        log.model_version, func.count().label("requests"),
        func.percentile_cont(0.5).within_group(log.latency_ms).label("p50_ms"),
        func.percentile_cont(0.95).within_group(log.latency_ms).label("p95_ms"),
        func.avg(case((log.status >= 400, 1), else_=0)).cast(Float).label("error_rate"),
        func.avg(log.prediction).cast(Float).label("predicted_positive_rate"),
    ).where(log.path == "/predict").group_by(log.model_version).order_by(log.model_version)
    return [dict(row) for row in session.execute(query).mappings()]
