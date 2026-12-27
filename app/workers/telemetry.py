"""Bounded cold-path worker queue for usage ledger writes, cache writes, and shadow evals.

Never silently drops accounting events: queue overflows and write failures increment
dedicated Prometheus counters and emit structured warnings.
"""

from __future__ import annotations

import asyncio
import logging
import random
from dataclasses import dataclass
from typing import Any

import numpy as np

from app.core.cache import SemanticCache
from app.db.models import EvaluationRecord
from app.db.session import Database
from app.observability.metrics import MetricsRegistry
from app.schemas.chat import ChatCompletionRequest, ChatCompletionResponse

logger = logging.getLogger(__name__)


@dataclass
class TelemetryJob:
    """Single cold-path job enqueued after the response is ready."""

    usage_record: dict[str, Any]
    cache_write: tuple[str, ChatCompletionRequest, str, np.ndarray, ChatCompletionResponse, str | None] | None = None
    shadow_eval_eligible: bool = False
    baseline_model: str = "strong-model"
    retries_left: int = 2


class TelemetryWorker:
    """Consumes cold-path jobs off the request hot path using a bounded asyncio.Queue."""

    def __init__(
        self,
        db: Database,
        cache: SemanticCache,
        metrics: MetricsRegistry,
        queue_maxsize: int = 1000,
        shadow_eval_sample_rate: float = 0.0,
    ) -> None:
        self._db = db
        self._cache = cache
        self._metrics = metrics
        self._queue: asyncio.Queue[TelemetryJob] = asyncio.Queue(maxsize=queue_maxsize)
        self._shadow_rate = shadow_eval_sample_rate
        self._task: asyncio.Task[None] | None = None
        self._running = False
        self.dropped_count = 0
        self.failure_count = 0

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._run(), name="routeguard-telemetry-worker")

    async def stop(self, drain_timeout_s: float = 5.0) -> None:
        if not self._running:
            return
        try:
            await asyncio.wait_for(self._queue.join(), timeout=drain_timeout_s)
        except TimeoutError:
            logger.warning("Telemetry worker timed out draining %d remaining jobs", self._queue.qsize())
        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    def enqueue(self, job: TelemetryJob) -> bool:
        """Non-blocking enqueue so the hot path never stalls on cold-path backpressure."""
        try:
            self._queue.put_nowait(job)
            self._metrics.telemetry_queue_depth.set(self._queue.qsize())
            return True
        except asyncio.QueueFull:
            self.dropped_count += 1
            self._metrics.telemetry_dropped_total.inc()
            logger.error(
                "Cold-path telemetry queue is full (dropped=%d request_id=%s)",
                self.dropped_count,
                job.usage_record.get("request_id"),
            )
            return False

    async def process_job(self, job: TelemetryJob) -> None:
        """Execute a single cold-path job (also callable directly in tests)."""
        try:
            await self._db.insert_usage_record(job.usage_record)
        except Exception as exc:
            self.failure_count += 1
            self._metrics.telemetry_failures_total.labels(job_type="usage_ledger").inc()
            logger.warning("Ledger write failed (%s): %s", job.usage_record.get("request_id"), exc)
            if job.retries_left > 0:
                job.retries_left -= 1
                self.enqueue(job)
                return

        if job.cache_write is not None:
            tenant_id, req, model_ver, embedding, resp, cache_ctrl = job.cache_write
            try:
                await self._cache.store(
                    tenant_id=tenant_id,
                    request=req,
                    model_version=model_ver,
                    embedding=embedding,
                    response=resp,
                    cache_control_header=cache_ctrl,
                )
            except Exception as exc:
                self.failure_count += 1
                self._metrics.telemetry_failures_total.labels(job_type="cache_write").inc()
                logger.warning("Cold-path cache write failed: %s", exc)

        if (
            job.shadow_eval_eligible
            and self._shadow_rate > 0.0
            and job.usage_record.get("selected_model") != job.baseline_model
            and random.random() < self._shadow_rate
        ):
            try:
                async with self._db.session() as session:
                    session.add(
                        EvaluationRecord(
                            request_id=str(job.usage_record["request_id"]),
                            tenant_id=str(job.usage_record["tenant_id"]),
                            dataset_version="shadow",
                            category=str(job.usage_record.get("route_name", "unknown")),
                            routed_model=str(job.usage_record["selected_model"]),
                            baseline_model=job.baseline_model,
                            status="queued",
                            notes="Sampled from live traffic for offline baseline comparison.",
                        )
                    )
                    await session.commit()
            except Exception as exc:
                self.failure_count += 1
                self._metrics.telemetry_failures_total.labels(job_type="shadow_eval").inc()
                logger.warning("Shadow eval record insert failed: %s", exc)

    async def _run(self) -> None:
        while self._running:
            try:
                job = await self._queue.get()
            except asyncio.CancelledError:
                break
            try:
                await self.process_job(job)
            finally:
                self._queue.task_done()
                self._metrics.telemetry_queue_depth.set(self._queue.qsize())
