"""Temporary application storage: result bundles, browser receipts and retention (#77).

The browser owns experiment history (#76). The server keeps a submission's outputs only until the
browser confirms it saved them, or until a declared retention period ends, whichever comes first.

* **Job credential.** Each submission gets a ``job_token``: an HMAC of its comparison ID under a
  secret kept in the results directory. Nothing secret is stored per job, a retried submission
  (same Idempotency-Key) gets the same token back, and knowing or guessing a run or comparison ID
  is not enough to download a bundle or acknowledge it.
* **Bundle.** Every record, export and referenced representation fit of one finished submission,
  serialized deterministically, so the same files always give the same bytes and SHA-256.
* **Receipt.** The browser sends back the SHA-256 of the bundle it saved. Only a matching digest
  counts, and repeating it is harmless.
* **Cleanup.** A finished submission becomes eligible once it is received, or once
  ``retention`` has passed since its last run finished. Cleanup removes its run folders and the
  fits no other kept submission uses, then keeps a small tombstone (so a returning browser learns
  *why* the results are gone) until the tombstone expires too. Queued or running jobs are never
  touched, and submissions made before this module existed are never managed. Deletion happens
  only when cleanup is enabled; it is off by default.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
import threading
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

BUNDLE_VERSION = 1
BUNDLE_KIND = "qcluster_result_bundle"
TERMINAL = ("completed", "failed", "lost")
RUN_ID = re.compile(r"^(run|zne)-[0-9a-f]{32}$")       # run folders and #83 diagnostic folders
FIT_ID = re.compile(r"^pca-[0-9a-f]{32}$")
EXPORTS = ("record.csv", "summary.csv", "input_features.csv")


def utc(value: str | None) -> datetime | None:
    return None if not value else datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def stamp(value: datetime) -> str:
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Credentials:
    """Job tokens derived from one server secret (created on first use, readable by the owner only).

    ``secret`` (QCLUSTER_JOB_SECRET) replaces the file where instances share no disk.
    """

    def __init__(self, path: Path, secret: str | None = None) -> None:
        self.path = path
        self._secret: bytes | None = hashlib.sha256(secret.encode()).digest() if secret else None
        self._lock = threading.Lock()

    def _key(self) -> bytes:
        with self._lock:
            if self._secret is None:
                if not self.path.is_file():
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    descriptor = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                        handle.write(secrets.token_hex(32))
                self._secret = bytes.fromhex(self.path.read_text(encoding="utf-8").strip())
            return self._secret

    def token(self, comparison_id: str) -> str:
        return hmac.new(self._key(), comparison_id.encode(), hashlib.sha256).hexdigest()

    def valid(self, comparison_id: str, token: str | None) -> bool:
        return bool(token) and hmac.compare_digest(self.token(comparison_id), token)


def serialize(bundle: dict[str, Any]) -> bytes:
    """Deterministic bytes: the same bundle content always hashes to the same digest."""
    return json.dumps(bundle, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_bundle(comparison_id: str, entry: dict[str, Any], jobs: list[dict[str, Any]], *,
                 load_record: Callable[[str], dict[str, Any] | None], load_fit: Callable[[str], dict[str, Any] | None],
                 envelope: Callable[[dict[str, Any], str | None, dict[str, Any] | None], dict[str, Any]],
                 export_text: Callable[[str, str, dict[str, Any]], str | None],
                 extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Everything a browser needs to inspect, compare and export one finished submission offline."""
    runs, fits = [], {}
    for job in jobs:
        record = load_record(job["run_id"])
        run: dict[str, Any] = {key: job.get(key) for key in (
            "run_id", "method", "noise", "optimizer", "representation", "state", "error",
            "submitted_at", "started_at", "finished_at")}
        if record is None:
            # Failed before a record was written, or lost: kept as such, never fabricated.
            run.update(envelope=None, exports={})
        else:
            source = None
            metadata = ((record.get("configuration") or {}).get("representation") or {}).get("input_metadata") or {}
            if isinstance(metadata.get("pca_source_id"), str) and FIT_ID.match(metadata["pca_source_id"]):
                source = metadata["pca_source_id"]
                fit = load_fit(source)
                if fit is not None:
                    fits[source] = fit
            run["envelope"] = envelope(record, source, fits.get(source) if source else None)
            exports = {}
            for name in EXPORTS:
                text = export_text(job["run_id"], name, record)
                if text is not None:
                    exports[name] = text
            run["exports"] = exports
        runs.append(run)
    finished = [job.get("finished_at") for job in jobs if job.get("finished_at")]
    bundle = {"kind": BUNDLE_KIND, "bundle_version": BUNDLE_VERSION, "api_version": "1",
              "comparison_id": comparison_id, "submitted_at": entry.get("submitted_at"),
              "finished_at": max(finished) if finished else None,
              "complete": all(run["envelope"] is not None for run in runs),
              "runs": runs, "fits": fits}
    if extra:
        bundle.update(extra)
    return bundle


class Retention:
    """When each finished submission may be removed, and the removal itself."""

    def __init__(self, store, results_dir: Path, *, retention: timedelta, tombstone: timedelta, enabled: bool,
                 clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        self.store, self.results_dir = store, results_dir
        self.retention, self.tombstone, self.enabled, self.clock = retention, tombstone, enabled, clock

    # ---- what a client is told -------------------------------------------------------------------
    def describe(self, comparison_id: str) -> dict[str, Any] | None:
        """Retention of a kept submission, for the comparison response (None if unmanaged)."""
        with self.store.lock:
            entry = self.store.data["comparisons"].get(comparison_id)
            if entry is None or not entry.get("managed"):
                return None
            jobs = [self.store.data["jobs"][i] for i in entry["run_ids"]]
            finished = self._finished(jobs)
            return {"cleanup_enabled": self.enabled, "retention_hours": self.retention.total_seconds() / 3600,
                    "received_at": entry.get("received_at"),
                    "expires_at": None if finished is None else stamp(finished + self.retention)}

    def removed(self, comparison_id: str) -> dict[str, Any] | None:
        with self.store.lock:
            return self.store.data.setdefault("removed", {}).get(comparison_id)

    def removed_run(self, run_id: str) -> tuple[str, dict[str, Any]] | None:
        with self.store.lock:
            for comparison_id, tomb in self.store.data.setdefault("removed", {}).items():
                if run_id in tomb["run_ids"]:
                    return comparison_id, tomb
            return None

    # ---- receipt -----------------------------------------------------------------------------------
    def receive(self, comparison_id: str, bundle_sha256: str) -> dict[str, Any]:
        """Record a confirmed receipt (the caller checked the digest). Idempotent."""
        with self.store.lock:
            entry = self.store.data["comparisons"][comparison_id]
            duplicate = entry.get("received_at") is not None
            if not duplicate:
                entry.update(received_at=stamp(self.clock()), bundle_sha256=bundle_sha256)
                self.store._save()
            return {"comparison_id": comparison_id, "received_at": entry["received_at"],
                    "bundle_sha256": entry["bundle_sha256"], "duplicate": duplicate,
                    "cleanup": {"enabled": self.enabled, "eligible": True}}

    # ---- cleanup -------------------------------------------------------------------------------------
    @staticmethod
    def _finished(jobs: list[dict[str, Any]]) -> datetime | None:
        if not jobs or any(job["state"] not in TERMINAL for job in jobs):
            return None
        times = [utc(job.get("finished_at") or job.get("submitted_at")) for job in jobs]
        return max(t for t in times if t is not None)

    def eligible(self, now: datetime | None = None) -> list[tuple[str, str]]:
        """(comparison ID, reason) of every managed, finished submission that may be removed now."""
        now = now or self.clock()
        out = []
        with self.store.lock:
            for comparison_id, entry in self.store.data["comparisons"].items():
                if not entry.get("managed"):
                    continue                                   # made before #77: never removed
                jobs = [self.store.data["jobs"][i] for i in entry["run_ids"]]
                finished = self._finished(jobs)
                if finished is None:
                    continue                                   # queued or running: never removed
                if entry.get("received_at"):
                    out.append((comparison_id, "received"))
                elif now >= finished + self.retention:
                    out.append((comparison_id, "expired"))
        return out

    def run_once(self, now: datetime | None = None) -> list[str]:
        """Remove what is eligible (when enabled) and forget expired tombstones. Returns the removed IDs."""
        now = now or self.clock()
        removed: list[str] = []
        with self.store.lock:
            if self.enabled:
                for comparison_id, reason in self.eligible(now):
                    self._remove(comparison_id, reason, now)
                    removed.append(comparison_id)
            tombs = self.store.data.setdefault("removed", {})
            forgotten = [cid for cid, tomb in tombs.items() if now >= utc(tomb["forget_after"])]
            for comparison_id in forgotten:
                del tombs[comparison_id]
                keys = [key for key, value in self.store.data["idempotency"].items()
                        if value["response"].get("comparison_id") == comparison_id]
                for key in keys:
                    del self.store.data["idempotency"][key]
            if removed or forgotten:
                self.store._save()
        return removed

    def _fits_in_use(self, excluding: str) -> set[str]:
        used = set()
        for comparison_id, entry in self.store.data["comparisons"].items():
            if comparison_id != excluding:
                for run_id in entry["run_ids"]:
                    used.update(self.store.data["jobs"][run_id].get("fit_ids") or [])
        return used

    def _remove(self, comparison_id: str, reason: str, now: datetime) -> None:
        entry = self.store.data["comparisons"][comparison_id]
        run_ids = list(entry["run_ids"])
        fit_ids = {fit for run_id in run_ids for fit in (self.store.data["jobs"][run_id].get("fit_ids") or [])}
        for run_id in run_ids:
            folder = self.results_dir / run_id
            if RUN_ID.match(run_id) and folder.is_dir():
                shutil.rmtree(folder)
        for fit_id in fit_ids - self._fits_in_use(comparison_id):    # a fit a kept submission uses stays
            path = self.results_dir / "fits" / f"{fit_id}.json"
            if FIT_ID.match(fit_id) and path.is_file():
                path.unlink()
        for run_id in run_ids:
            del self.store.data["jobs"][run_id]
        del self.store.data["comparisons"][comparison_id]
        self.store.data.setdefault("removed", {})[comparison_id] = {
            "reason": reason, "removed_at": stamp(now), "forget_after": stamp(now + self.tombstone),
            "run_ids": run_ids, "received_at": entry.get("received_at"), "bundle_sha256": entry.get("bundle_sha256")}


class Janitor:
    """Runs ``Retention.run_once`` now and then on a daemon thread."""

    def __init__(self, retention: Retention, interval_seconds: float) -> None:
        self.retention, self.interval = retention, interval_seconds
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, name="qcluster-janitor", daemon=True)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.retention.run_once()
            except Exception:  # noqa: BLE001 - a failed sweep is retried next time, never kills the server
                import traceback
                traceback.print_exc()
            self._stop.wait(self.interval)
