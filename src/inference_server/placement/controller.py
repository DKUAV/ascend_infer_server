"""Coordinate live routing, residency, and durable placement revisions."""

import asyncio
import json
import sqlite3
from collections import deque
from dataclasses import dataclass, field
from hashlib import sha256
from math import ceil, isfinite, log2
from time import monotonic
from typing import Literal

import httpx
from pydantic import BaseModel, Field, ValidationError

from inference_server.api.config import GatewayConfig, Runtime
from inference_server.logger import logger
from inference_server.placement.planner import (
    Change,
    Plan,
    fits,
    profiles_for,
    startup_order,
    suggest,
)
from inference_server.placement.store import PlanStore

type Availability = Literal["ready", "cold", "unavailable"]
type Key = tuple[str, str, str]


class ModelState(BaseModel):
    """Describe availability and cumulative measurements on a worker."""

    model_id: str
    version: str
    artifact_release: str | None = None
    availability: Availability
    residency: str
    completed: int = Field(default=0, ge=0)
    execution_seconds: float = Field(default=0, ge=0, allow_inf_nan=False)
    cold_starts: int = Field(default=0, ge=0)

    def follows(self, residency: str) -> bool:
        """Check that the worker applied a policy and can serve accordingly.

        Parameters
        ----------
        residency
            Desired policy for this model instance.

        Returns
        -------
        bool
            Whether the reported policy and readiness satisfy the request.
        """
        expected = {
            "resident": {"ready"},
            "on_demand": {"ready", "cold"},
            "disabled": {"unavailable"},
        }
        return self.residency == residency and self.availability in expected[residency]

    @property
    def counters(self) -> tuple[int, float, int]:
        """Read the cumulative worker counters for this release.

        Returns
        -------
        tuple[int, float, int]
            Completions, execution seconds, and cold starts, in that order.
        """
        return self.completed, self.execution_seconds, self.cold_starts


class WorkerState(BaseModel):
    """Describe the eligible releases and physical state of a worker."""

    runtime: Runtime
    image_release: str | None = None
    healthy: bool
    free_bytes: int = Field(ge=0)
    models: list[ModelState]


@dataclass
class Observation:
    """Count offered traffic while bounding latency sample storage."""

    count: int = 0
    misses: int = 0
    bytes_total: int = 0
    latency: deque[float] = field(default_factory=lambda: deque(maxlen=2048))
    queue: deque[float] = field(default_factory=lambda: deque(maxlen=2048))


class Controller:
    """Own one gateway's live routing table and scheduling loop."""

    def __init__(self, config: GatewayConfig, client: httpx.AsyncClient) -> None:
        """Fingerprint the catalog and worker inventory, including release identities."""
        self.config = config
        self.client = client
        self.profiles = profiles_for(config.models)
        self.inventory = config.service.worker_inventory
        deployment = json.dumps(
            {
                "models": {
                    name: model.model_dump(mode="json")
                    for name, model in config.models.items()
                },
                "workers": {
                    name: worker.model_dump(mode="json")
                    for name, worker in self.inventory.items()
                },
                "addresses": {
                    name: str(address)
                    for name, address in config.service.workers.items()
                },
                "target": config.service.latency_target_seconds,
            },
            sort_keys=True,
        )
        self.deployment = sha256(deployment.encode()).hexdigest()
        self.store = PlanStore(config.service.state_db)
        self.plan = config.placement
        self.revision = 0
        self.states: dict[str, WorkerState] = {}
        self.retiring: set[Key] = set()
        self.inflight: dict[Key, int] = {}
        self.round_robin: dict[str, int] = {}
        self.observations: dict[str, Observation] = {}
        self.previous: dict[Key, tuple[int, float, int]] = {}
        self.window_matches_releases = True
        self.cooldown: dict[str, float] = {}
        self.window_started = monotonic()
        self.sustained = 0
        self.previous_change: Change | None = None
        self.changed_model: str | None = None

    async def start(self) -> None:
        """Restore a compatible measured plan or reconcile the initial plan."""
        initial = self.config.placement
        try:
            previous = self.store.latest(self.deployment)
        except (ValueError, sqlite3.Error):
            previous = None
            logger.exception("Could not load the most recent placement")
        if previous is not None:
            self.retiring.update(
                (name, placement.version, worker)
                for name, placement in previous.items()
                for worker in placement.workers
            )
        await self.refresh()
        if self.config.service.startup_plan == "best":
            try:
                best = self.store.best(self.deployment)
                if best is not None:
                    self.config.validate_placement(best)
                    if (
                        fits(best, self.profiles, self.inventory)
                        and self._matches_release_identity(best)
                        and await self.reconcile(best)
                    ):
                        await self.refresh()
                        if self._matches_release_identity(best, require_ready=True):
                            await self._activate(
                                best, "restored best verified placement"
                            )
                            return
            except (ValueError, sqlite3.Error):
                logger.exception("Could not restore the best placement")
            logger.warning("Starting from the initial placement")
        if not fits(initial, self.profiles, self.inventory):
            raise ValueError(
                "Initial plan exceeds the model or worker resource profile"
            )
        await self.reconcile(initial)
        await self._activate(initial, "initial placement")

    async def refresh(self) -> None:
        """Read worker state concurrently and exclude failed workers from routing."""
        names = sorted(self.inventory)
        results = await asyncio.gather(*(self._status(name) for name in names))
        self.states = {
            name: state
            for name, state in zip(names, results, strict=True)
            if state is not None
        }
        self._note_release_observation()

    async def run(self) -> None:
        """Reconcile readiness and evaluate stable observation windows."""
        interval = self.config.service.observation_seconds
        while True:
            await asyncio.sleep(min(2, interval))
            try:
                await self.refresh()
                await self.reconcile(self.plan)
                if monotonic() - self.window_started >= interval:
                    await self.evaluate()
            except (ValueError, sqlite3.Error):
                logger.exception("Placement iteration failed")

    def acquire(self, name: str) -> Key | None:
        """Lease one route for an admitted inference request."""
        plan = self.plan[name]
        ready = [
            worker
            for worker in plan.workers
            if self._availability(name, plan.version, worker) == "ready"
        ]
        usable = ready or [
            worker
            for worker in plan.workers
            if plan.residency == "on_demand"
            and self._availability(name, plan.version, worker) == "cold"
        ]
        if not usable:
            return None
        index = self.round_robin.get(name, 0)
        self.round_robin[name] = index + 1
        key = (name, plan.version, usable[index % len(usable)])
        self.inflight[key] = self.inflight.get(key, 0) + 1
        return key

    def release(self, key: Key) -> None:
        """Release a route lease after forwarding finishes."""
        remaining = self.inflight[key] - 1
        if remaining:
            self.inflight[key] = remaining
        else:
            del self.inflight[key]

    def observe(
        self,
        name: str,
        elapsed: float,
        success: bool,
        image_bytes: int,
        *,
        revision: int | None = None,
        queued: float = 0,
    ) -> None:
        """Account for offered requests, including timeouts and capacity rejections."""
        if revision is not None and revision != self.revision:
            return
        target = (
            self.profiles[name].deadline_seconds
            or self.config.service.latency_target_seconds
        )
        observed = self.observations.setdefault(name, Observation())
        observed.count += 1
        observed.misses += not success or elapsed > target
        observed.bytes_total += image_bytes
        observed.latency.append(elapsed / target)
        if isfinite(queued) and queued >= 0:
            observed.queue.append(queued / target)

    def availability(self, name: str) -> Availability:
        """Report readiness across all placements for one release."""
        assignment = self.plan[name]
        states = {
            self._availability(name, assignment.version, worker)
            for worker in assignment.workers
        }
        if "ready" in states:
            return "ready"
        return (
            "cold"
            if "cold" in states and assignment.residency == "on_demand"
            else "unavailable"
        )

    async def reconcile(self, plan: Plan) -> bool:
        """Retire obsolete allocations and apply policies to eligible workers."""
        desired = {
            (name, placement.version, worker): placement.residency
            for name, placement in plan.items()
            for worker in placement.workers
        }
        actual = self._reported_models()
        self.retiring.update(
            key
            for key, model in actual.items()
            if model.residency != "disabled" and key not in desired
        )
        self.retiring.difference_update(desired)
        for key in tuple(self.retiring):
            if key not in self.inflight and await self._set(key, "disabled"):
                self.retiring.discard(key)
        success = True
        for name in startup_order(list(plan), self.profiles):
            placement = plan[name]
            for worker in placement.workers:
                key = (name, placement.version, worker)
                current = actual.get(key)
                if current is not None and current.follows(placement.residency):
                    continue
                success = await self._set(key, placement.residency) and success
        return success

    async def apply(self, change: Change) -> bool:
        """Stage a runtime change, commit the revision, then retire drained copies."""
        old = self.plan[change.model]
        new = change.placement
        changed = {**self.plan, change.model: new}
        self.config.validate_placement(changed)
        if not fits(changed, self.profiles, self.inventory):
            return False
        applied: list[tuple[Key, str]] = []
        try:
            for worker in new.workers:
                previous = old.residency if worker in old.workers else "disabled"
                if previous == new.residency:
                    continue
                key = (change.model, new.version, worker)
                applied.append((key, previous))
                if not await self._set(key, new.residency):
                    return False
            await self._activate(changed, change.reason)
            logger.info(
                "Placement changed model={} version={} workers={} residency={} reason={}",
                change.model,
                new.version,
                ",".join(new.workers),
                new.residency,
                change.reason,
            )
            self.changed_model = change.model
            return True
        finally:
            if self.plan is changed:
                self.retiring.update(
                    (change.model, old.version, worker)
                    for worker in old.workers
                    if worker not in new.workers
                )
            else:
                for key, previous in reversed(applied):
                    if not await self._set(key, previous) and previous == "disabled":
                        self.retiring.add(key)

    async def evaluate(self) -> None:
        """Score a window and apply at most one sustained placement improvement."""
        now = monotonic()
        duration = max(now - self.window_started, 0.001)
        self.window_started = now
        observed, self.observations = self.observations, {}
        matched_window = self.window_matches_releases
        self.window_matches_releases = self._matches_release_identity(self.plan)
        demand = {}
        cold_starts: dict[str, int] = {}
        actual = self._reported_models()
        samples = {key: model.counters for key, model in actual.items()}
        previous, self.previous = self.previous, samples
        targets: dict[str, set[str]] = {name: set() for name in self.plan}
        for name, version, worker in actual:
            if name in self.plan and version == self.plan[name].version:
                targets[name].add(worker)
        for name, profile in self.profiles.items():
            completed = 0
            execution = 0.0
            for worker in targets[name]:
                key = (name, self.plan[name].version, worker)
                current = samples[key]
                old = previous.get(key, current)
                completed += max(0, current[0] - old[0])
                execution += max(0, current[1] - old[1])
                cold_starts[name] = cold_starts.get(name, 0) + max(
                    0, current[2] - old[2]
                )
            service = (
                execution / completed
                if completed and execution
                else profile.service_seconds
            )
            if name in observed:
                demand[name] = observed[name].count / duration * service
        total = sum(item.count for item in observed.values())
        planned = {
            (name, placement.version, worker): placement.residency
            for name, placement in self.plan.items()
            for worker in placement.workers
        }
        active_workers = {worker for _, _, worker in planned}
        enough_memory = all(
            worker in self.states
            and self.states[worker].healthy
            and self.states[worker].free_bytes >= self.inventory[worker].headroom_bytes
            for worker in active_workers
        )
        reliable = {name: item for name, item in observed.items() if item.count >= 3}
        if reliable and (self.changed_model is None or self.changed_model in reliable):
            rate_key = [
                (
                    name,
                    round(log2(max(item.count / duration, 0.01))),
                    round(log2(max(item.bytes_total / item.count, 1))),
                )
                for name, item in sorted(reliable.items())
            ]
            tail = max(
                sorted(item.latency)[ceil(len(item.latency) * 0.95) - 1]
                for item in reliable.values()
            )
            misses = sum(item.misses for item in observed.values()) / total
            if (
                tail <= 1
                and misses <= 0.05
                and enough_memory
                and planned.keys() <= previous.keys() & actual.keys()
                and all(actual[key].follows(policy) for key, policy in planned.items())
                and matched_window
                and self.window_matches_releases
            ):
                await asyncio.to_thread(
                    self.store.evaluate,
                    self.revision,
                    json.dumps(rate_key),
                    (misses, tail, sum(cold_starts.values()) / total),
                )

        pressure = {
            worker
            for worker, state in self.states.items()
            if state.healthy
            and state.free_bytes < self.inventory[worker].headroom_bytes * 1.5
        }
        change = suggest(
            self.plan,
            self.profiles,
            self.inventory,
            demand,
            {name for name, expires in self.cooldown.items() if expires > now},
            cold_starts,
            pressure,
            targets=targets,
        )
        if (
            change is not None
            and self.plan[change.model].workers != change.placement.workers
        ):
            source = set(self.plan[change.model].workers)
            affected = [
                item
                for name, item in reliable.items()
                if source.intersection(self.plan[name].workers)
            ]
            if not any(
                max(item.latency, default=0) >= 0.75
                or max(item.queue, default=0) >= 0.1
                or item.misses > 0
                for item in affected
            ):
                change = None
        self.sustained = (
            (self.sustained + 1 if change == self.previous_change else 1)
            if change
            else 0
        )
        self.previous_change = change
        if change is not None and self.sustained >= 2:
            logger.info(
                "Proposed placement change for {}: {}", change.model, change.reason
            )
            if self.config.service.auto_schedule and await self.apply(change):
                self.cooldown[change.model] = (
                    now + 2 * self.config.service.observation_seconds
                )
            self.sustained = 0

    async def _activate(self, plan: Plan, reason: str) -> None:
        """Publish the durable route revision and reset the observation window."""
        write = asyncio.create_task(
            asyncio.to_thread(self.store.activate, self.deployment, plan, reason)
        )
        try:
            revision = await asyncio.shield(write)
        except asyncio.CancelledError:
            try:
                revision = await write
            except Exception:  # noqa: BLE001 - Log the write failure and propagate cancellation.
                logger.exception("Placement write failed during shutdown")
            else:
                self._publish(plan, revision)
            raise
        self._publish(plan, revision)

    def _publish(self, plan: Plan, revision: int) -> None:
        """Install the committed in-memory route for new requests."""
        self.revision = revision
        self.plan = plan
        logger.info(
            "Activated placement revision={:d} models={:d}", revision, len(plan)
        )
        self.changed_model = None
        self.observations.clear()
        self.previous = {
            key: model.counters for key, model in self._reported_models().items()
        }
        self.window_matches_releases = self._matches_release_identity(plan)
        self.window_started = monotonic()

    def _reported_models(self) -> dict[Key, ModelState]:
        """Index the exact releases reported by currently healthy workers."""
        return {
            (model.model_id, model.version, worker): model
            for worker, state in self.states.items()
            if state.healthy
            for model in state.models
        }

    def _note_release_observation(self) -> None:
        """Exclude a window once its planned release identities stop matching."""
        if self.window_matches_releases:
            self.window_matches_releases = self._matches_release_identity(self.plan)

    def _matches_release_identity(
        self, plan: Plan, *, require_ready: bool = False
    ) -> bool:
        """Check the release reported by each planned instance before trusting scores.

        Parameters
        ----------
        plan
            Placement whose workers and artifacts must match the catalog and inventory.
        require_ready
            Also require the reported residency and readiness to satisfy the plan.

        Returns
        -------
        bool
            Whether all planned instances have matching, known release identifiers.
        """
        actual = self._reported_models()
        for name, placement in plan.items():
            artifact = self.config.models[name].artifact_release
            for worker in placement.workers:
                key = (name, placement.version, worker)
                image = self.inventory[worker].image_release
                if (
                    key not in actual
                    or not image
                    or not artifact
                    or self.states[worker].image_release != image
                    or actual[key].artifact_release != artifact
                    or (require_ready and not actual[key].follows(placement.residency))
                ):
                    return False
        return True

    def _availability(self, name: str, version: str, worker: str) -> Availability:
        """Read readiness of one version without doing I/O on the request path."""
        state = self.states.get(worker)
        if state is not None and state.healthy:
            for model in state.models:
                if (model.model_id, model.version) == (name, version):
                    return model.availability
        return "unavailable"

    async def _status(self, worker: str) -> WorkerState | None:
        """Fetch and verify a worker's runtime and release inventory."""
        base = str(self.config.service.workers[worker]).rstrip("/")
        try:
            async with asyncio.timeout(self.config.service.request_timeout_seconds):
                response = await self.client.get(f"{base}/internal/state")
            response.raise_for_status()
            state = WorkerState.model_validate_json(response.content)
            if state.runtime == self.inventory[worker].runtime:
                return state
        except (TimeoutError, httpx.HTTPError, ValidationError):
            return None
        return None

    async def _set(self, key: Key, policy: str) -> bool:
        """Apply an idempotent control action and update observed readiness."""
        name, version, worker = key
        state = self.states.get(worker)
        if state is None or not state.healthy:
            return False
        model = next(
            (
                item
                for item in state.models
                if (item.model_id, item.version) == (name, version)
            ),
            None,
        )
        if model is None:
            return policy == "disabled"
        base = str(self.config.service.workers[worker]).rstrip("/")
        timeout = self.config.service.control_timeout_seconds
        try:
            async with asyncio.timeout(timeout):
                response = await self.client.put(
                    f"{base}/internal/models/{name}/versions/{version}/residency",
                    json={"residency": policy},
                    timeout=timeout,
                )
            response.raise_for_status()
        except (TimeoutError, httpx.HTTPError):
            logger.warning(
                "Could not set {}@{} on {} to {}", name, version, worker, policy
            )
            return False
        reported = await self._status(worker)
        if reported is None:
            self.states.pop(worker, None)
            self._note_release_observation()
            return False
        self.states[worker] = reported
        self._note_release_observation()
        if not reported.healthy:
            return False
        for item in reported.models:
            if (item.model_id, item.version) == (name, version):
                return item.follows(policy)
        return policy == "disabled"
