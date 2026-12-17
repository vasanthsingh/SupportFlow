"""Background worker with a durable MongoDB job queue.

Why MongoDB as the queue: the session state already lives there, so job + state share
one durable store, and the project needs no extra infrastructure. Guarantees:

  * durable      a job is a document; nothing is lost if a process dies
  * no duplicates a unique partial index allows one active job per session
  * acknowledge  a job is marked done only after the session state was persisted
  * leases       a claimed job carries a lease renewed by heartbeats; if the worker
                 crashes the lease expires and another worker re-claims the job
  * dead letter  after JOB_MAX_ATTEMPTS the job is parked as "dead", the session FAILED
  * sweeper      re-enqueues sessions that need work but have no job (e.g. the API
                 crashed between creating a session and its job, or an approval was
                 decided while the previous job was still finishing)

Run:  python -m app.worker
"""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import os
import signal
import socket
import uuid
from typing import Any

from bson import ObjectId
from pymongo import ReturnDocument
from pymongo.asynchronous.database import AsyncDatabase
from pymongo.errors import DuplicateKeyError

from app.agent.support_agent import AgentFactory
from app.config import Settings, get_settings
from app.db import mongo, utcnow
from app.harness.errors import ConcurrencyError, error_payload
from app.harness.state import ACTIVE_STATES, AgentStatus
from app.services.settings import load_settings

log = logging.getLogger("supportflow.worker")


class JobQueue:
    def __init__(self, db: AsyncDatabase, *, lease_s: int = 60, max_attempts: int = 5) -> None:
        self.db = db
        self.lease_s = lease_s
        self.max_attempts = max_attempts

    async def enqueue(self, job_type: str, session_id: ObjectId, delay_s: float = 0) -> tuple[dict[str, Any], bool]:
        now = utcnow()
        job = {
            "type": job_type, "session_id": session_id, "status": "queued", "active": True,
            "dedupe_key": f"session:{session_id}", "attempts": 0, "max_attempts": self.max_attempts,
            "available_at": now + dt.timedelta(seconds=delay_s), "lease_owner": None, "lease_expires_at": None,
            "last_error": None, "created_at": now, "updated_at": now,
        }
        try:
            job["_id"] = (await self.db.jobs.insert_one(job)).inserted_id
            return job, True
        except DuplicateKeyError:
            existing = await self.db.jobs.find_one({"dedupe_key": job["dedupe_key"], "active": True})
            return existing or job, False

    async def claim(self, worker_id: str) -> dict[str, Any] | None:
        now = utcnow()
        job = await self.db.jobs.find_one_and_update(
            {"active": True, "available_at": {"$lte": now},
             "$or": [{"status": "queued"}, {"status": "leased", "lease_expires_at": {"$lt": now}}]},
            {"$set": {"status": "leased", "lease_owner": worker_id, "lease_expires_at": now + dt.timedelta(seconds=self.lease_s),
                      "updated_at": now}, "$inc": {"attempts": 1}, "$min": {"first_claimed_at": now}},
            sort=[("available_at", 1)],
            return_document=ReturnDocument.AFTER,
        )
        if job and job["attempts"] > job["max_attempts"]:
            await self.dead_letter(job, f"exceeded {job['max_attempts']} attempts")
            return None
        return job

    async def heartbeat(self, job: dict[str, Any], worker_id: str) -> bool:
        res = await self.db.jobs.update_one(
            {"_id": job["_id"], "lease_owner": worker_id, "status": "leased"},
            {"$set": {"lease_expires_at": utcnow() + dt.timedelta(seconds=self.lease_s)}},
        )
        return res.matched_count == 1

    async def ack(self, job: dict[str, Any], worker_id: str) -> None:
        await self.db.jobs.update_one(
            {"_id": job["_id"], "lease_owner": worker_id},
            {"$set": {"status": "done", "active": False, "finished_at": utcnow(), "updated_at": utcnow()}},
        )

    async def release(self, job: dict[str, Any], worker_id: str) -> None:
        """Graceful shutdown: hand the job back without counting the attempt."""
        await self.db.jobs.update_one(
            {"_id": job["_id"], "lease_owner": worker_id},
            {"$set": {"status": "queued", "lease_owner": None, "lease_expires_at": None, "updated_at": utcnow()},
             "$inc": {"attempts": -1}},
        )

    async def fail(self, job: dict[str, Any], worker_id: str, error: str) -> None:
        if job["attempts"] >= job["max_attempts"]:
            await self.dead_letter(job, error)
            return
        delay = min(300, 2 ** job["attempts"])
        await self.db.jobs.update_one(
            {"_id": job["_id"], "lease_owner": worker_id},
            {"$set": {"status": "queued", "lease_owner": None, "lease_expires_at": None, "last_error": error[:500],
                      "available_at": utcnow() + dt.timedelta(seconds=delay), "updated_at": utcnow()}},
        )

    async def dead_letter(self, job: dict[str, Any], error: str) -> None:
        await self.db.jobs.update_one(
            {"_id": job["_id"]},
            {"$set": {"status": "dead", "active": False, "last_error": error[:500], "updated_at": utcnow()}},
        )
        session = await self.db.agent_sessions.find_one({"_id": job["session_id"]}, {"status": 1})
        if session and session["status"] not in (AgentStatus.COMPLETED, AgentStatus.FAILED, AgentStatus.CANCELLED):
            await self.db.agent_sessions.update_one(
                {"_id": job["session_id"]},
                {"$set": {"status": AgentStatus.FAILED.value, "state.status": AgentStatus.FAILED.value,
                          "state.failure": {"kind": "dependency", "type": "DeadLetter", "message": f"Job dead-lettered: {error[:300]}"}},
                 "$inc": {"version": 1}},
            )
        log.error("job dead-lettered", extra={"job_id": str(job["_id"]), "error": error[:200]})

    async def stats(self) -> dict[str, int]:
        rows = await (await self.db.jobs.aggregate([{"$group": {"_id": "$status", "n": {"$sum": 1}}}])).to_list(10)
        return {r["_id"]: r["n"] for r in rows}


class Worker:
    def __init__(self, db: AsyncDatabase, env: Settings, factory: AgentFactory | None = None, *,
                 worker_id: str | None = None, concurrency: int | None = None) -> None:
        self.db = db
        self.env = env
        self.factory = factory or AgentFactory(env)
        self.queue = JobQueue(db, lease_s=env.job_lease_seconds, max_attempts=env.job_max_attempts)
        self.worker_id = worker_id or f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:6]}"
        self.concurrency = concurrency or env.worker_concurrency
        self.running: dict[str, asyncio.Task] = {}
        self.processed = 0
        self.failed = 0
        self._stop = asyncio.Event()

    def stop(self) -> None:
        self._stop.set()

    async def run_session(self, session_id: str) -> Any:
        """Run one session to its next stopping point (also used by tests/evaluation)."""
        agent_settings = await load_settings(self.db)
        runtime = self.factory.build(self.db, agent_settings)
        return await runtime.run(session_id)

    async def process(self, job: dict[str, Any]) -> None:
        sid = str(job["session_id"])
        beat = asyncio.create_task(self._heartbeat(job))
        try:
            agent_settings = await load_settings(self.db)
            hard_timeout = agent_settings.limits.max_duration_s + 120
            await asyncio.wait_for(self.run_session(sid), timeout=hard_timeout)
            await self.queue.ack(job, self.worker_id)
            self.processed += 1
        except asyncio.CancelledError:
            await asyncio.shield(self.queue.release(job, self.worker_id))
            raise
        except ConcurrencyError:
            await self.queue.ack(job, self.worker_id)  # another worker owns the session now
        except Exception as exc:  # noqa: BLE001
            self.failed += 1
            log.exception("job failed", extra={"job_id": str(job["_id"]), "session_id": sid})
            await self.queue.fail(job, self.worker_id, f"{error_payload(exc)}")
        finally:
            beat.cancel()

    async def _heartbeat(self, job: dict[str, Any]) -> None:
        while True:
            await asyncio.sleep(max(1.0, self.queue.lease_s / 3))
            if not await self.queue.heartbeat(job, self.worker_id):
                log.warning("lost job lease", extra={"job_id": str(job["_id"])})
                return

    async def sweep(self) -> int:
        """Re-enqueue sessions that need work but have no active job. Returns jobs created."""
        created = 0
        active_jobs = {j["session_id"] async for j in self.db.jobs.find({"active": True}, {"session_id": 1})}
        stale = utcnow() - dt.timedelta(seconds=self.queue.lease_s)
        needs_run = self.db.agent_sessions.find(
            {"status": {"$in": [AgentStatus.QUEUED.value, *(s.value for s in ACTIVE_STATES)]}, "updated_at": {"$lt": stale}},
            {"_id": 1},
        )
        async for s in needs_run:
            if s["_id"] not in active_jobs:
                _, ok = await self.queue.enqueue("recover", s["_id"])
                created += ok
        async for s in self.db.agent_sessions.find({"status": AgentStatus.WAITING_FOR_APPROVAL.value}, {"_id": 1, "state.pending_approval": 1}):
            pending = (s.get("state") or {}).get("pending_approval") or {}
            if s["_id"] in active_jobs or not pending.get("approval_id"):
                continue
            approval = await self.db.approval_requests.find_one({"_id": ObjectId(pending["approval_id"])}, {"status": 1, "expires_at": 1})
            if approval and (approval["status"] != "pending" or approval["expires_at"] < utcnow()):
                _, ok = await self.queue.enqueue("resume", s["_id"])
                created += ok
        return created

    async def _report(self) -> None:
        await self.db.workers.update_one(
            {"_id": self.worker_id},
            {"$set": {"heartbeat_at": utcnow(), "running": len(self.running), "processed": self.processed,
                      "failed": self.failed, "concurrency": self.concurrency},
             "$setOnInsert": {"started_at": utcnow()}},
            upsert=True,
        )

    async def run_forever(self) -> None:
        log.info("worker started", extra={"worker_id": self.worker_id, "concurrency": self.concurrency})
        last_sweep = 0.0
        loop = asyncio.get_running_loop()
        while not self._stop.is_set():
            try:
                if loop.time() - last_sweep > 5:
                    await self.sweep()
                    await self._report()
                    last_sweep = loop.time()
                while len(self.running) < self.concurrency:
                    job = await self.queue.claim(self.worker_id)
                    if job is None:
                        break
                    task = asyncio.create_task(self.process(job))
                    self.running[str(job["_id"])] = task
                    task.add_done_callback(lambda _t, k=str(job["_id"]): self.running.pop(k, None))
            except Exception:  # noqa: BLE001 - e.g. MongoDB briefly unavailable: keep the worker alive
                log.exception("worker loop error; retrying")
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.env.worker_poll_interval_s)
            except TimeoutError:
                pass
        await self.shutdown()

    async def shutdown(self, grace_s: float = 20.0) -> None:
        """Let running jobs finish within the grace period; release the rest."""
        if self.running:
            log.info("draining jobs", extra={"count": len(self.running)})
            _done, pending = await asyncio.wait(list(self.running.values()), timeout=grace_s)
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
        await self.db.workers.delete_one({"_id": self.worker_id})
        log.info("worker stopped", extra={"worker_id": self.worker_id})


async def main() -> None:
    from app.observability import setup_logging, setup_tracing

    env = get_settings()
    setup_logging(env)
    setup_tracing(env, service_suffix="worker")
    db = mongo.connect(env.mongodb_uri, env.mongodb_db, env.mongodb_timeout_ms)
    worker = Worker(db, env)
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            asyncio.get_running_loop().add_signal_handler(sig, worker.stop)
        except NotImplementedError:  # Windows
            signal.signal(sig, lambda *_: worker.stop())
    try:
        await worker.run_forever()
    finally:
        await mongo.close()


if __name__ == "__main__":
    asyncio.run(main())
