"""Test measured feasibility, placement transitions, and startup recovery."""

import asyncio
import sqlite3
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from pydantic import AnyHttpUrl

from inference_server.api.config import (
    GatewayConfig,
    ModelProfile,
    ModelRelease,
    Placement,
    ServiceConfig,
    WorkerCapacity,
)
from inference_server.placement import controller as controller_module
from inference_server.placement.controller import Controller
from inference_server.placement.planner import (
    Change,
    fits,
    initial_plan,
    profiles_for,
    suggest,
)
from inference_server.placement.store import PlanStore

ARTIFACT_RELEASE = "test-artifact-1"
IMAGE_RELEASE = "registry.example/worker:v1"


def release(memory: int = 40) -> ModelRelease:
    """Build an OM release with a reproducible resource footprint."""
    return ModelRelease(
        version="1",
        task="detection",
        artifact_release=ARTIFACT_RELEASE,
        profile=ModelProfile(
            runtime="om",
            resident_bytes=memory,
            load_bytes=memory + 10,
            workspace_bytes=10,
            service_seconds=0.1,
        ),
    )


def test_initial_planner_uses_compatible_cards() -> None:
    """Fit colocated resident and cold models and flag impossible placements."""
    workers = {
        "om": WorkerCapacity(runtime="om", memory_bytes=90),
        "torch": WorkerCapacity(runtime="torch", memory_bytes=500),
    }
    models = {"a": release(60), "b": release(20)}
    plan = initial_plan(models, workers)
    assert {assignment.worker for assignment in plan.values()} == {"om"}
    assert fits(plan, profiles_for(models), workers)
    models["oversize"] = release(100)
    with pytest.raises(ValueError, match="oversize"):
        initial_plan(models, workers)


def test_load_peak_blocks_warmup() -> None:
    """Check loading order as well as the final resident footprint."""
    profiles = {
        name: ModelProfile(
            runtime="om", resident_bytes=35, load_bytes=65, service_seconds=0.1
        )
        for name in ("a", "b")
    }
    plan = {name: Placement(version="1", worker="left") for name in profiles}
    assert not fits(
        plan, profiles, {"left": WorkerCapacity(runtime="om", memory_bytes=90)}
    )


def test_initial_planner_reconsiders_residency_under_pressure() -> None:
    """Fit both models on demand when a greedy resident choice blocks placement."""
    layout = initial_plan(
        {name: release(60) for name in ("a", "b")},
        {"left": WorkerCapacity(runtime="om", memory_bytes=100)},
    )
    assert all(placement.residency == "on_demand" for placement in layout.values())


def test_initial_planner_reconsiders_worker_choices() -> None:
    """Repack deadline-bound models when greedy assignment needs a third card."""
    models = {
        f"model-{index}": ModelRelease(
            version="1",
            task="detection",
            profile=ModelProfile(
                runtime="om",
                resident_bytes=size,
                load_bytes=size,
                service_seconds=0.1,
                deadline_seconds=1,
            ),
        )
        for index, size in enumerate((6, 5, 3, 2, 2, 2))
    }
    workers = {
        name: WorkerCapacity(runtime="om", memory_bytes=10)
        for name in ("left", "right")
    }
    plan = initial_plan(models, workers)
    assert fits(plan, profiles_for(models), workers)
    assert all(placement.residency == "resident" for placement in plan.values())


def test_scheduler_suggests_replica_only_for_sustained_demand() -> None:
    """Find an eligible replica and honor the cooldown set."""
    workers = {
        name: WorkerCapacity(runtime="om", memory_bytes=100)
        for name in ("left", "right")
    }
    plan = {"a": Placement(version="1", worker="left")}
    profiles = profiles_for({"a": release()})
    assert (
        suggest(
            plan,
            profiles,
            workers,
            {"a": 0.1},
            set(),
            {},
            set(),
            targets={"a": set(workers)},
        )
        is None
    )
    assert (
        suggest(
            plan,
            profiles,
            workers,
            {"a": 1.2},
            {"a"},
            {},
            set(),
            targets={"a": set(workers)},
        )
        is None
    )
    change = suggest(
        plan,
        profiles,
        workers,
        {"a": 1.2},
        set(),
        {},
        set(),
        targets={"a": set(workers)},
    )
    assert change is not None and change.placement.replicas == ("right",)


def test_store_preserves_best_and_latest_independently(tmp_path: Path) -> None:
    """Round-trip the last plan and the verified best plan after a restart."""
    path = tmp_path / "plans.sqlite"
    store = PlanStore(path)
    first = {"a": Placement(version="1", worker="left")}
    second = {"a": Placement(version="1", worker="right")}
    revision = store.activate("deployment", first, "baseline")
    store.evaluate(revision, "traffic", (0, 0.4, 0))
    revision = store.activate("deployment", second, "move")
    store.evaluate(revision, "traffic", (0, 0.7, 0))
    restored = PlanStore(path)
    assert restored.latest("deployment") == second
    assert restored.best("deployment") == first
    assert restored.best("incompatible") is None


class Cluster:
    """Implement worker RPCs without hardware and record their side effects."""

    def __init__(self) -> None:
        """Start with two workers eligible for the same version."""
        self.residency = {"left": "disabled", "right": "disabled"}
        self.fail_right = False
        self.missing: set[str] = set()
        self.cold_starts: dict[str, int] = {}
        self.artifacts: dict[str, str | None] = {}
        self.images: dict[str, str | None] = {}
        self.controls: list[tuple[str, str]] = []

    def http(self, request: httpx.Request) -> httpx.Response:
        """Report or change one worker's readiness."""
        worker = request.url.host
        if request.method == "PUT":
            import json

            policy = json.loads(request.content)["residency"]
            self.controls.append((worker, policy))
            if self.fail_right and worker == "right" and policy == "resident":
                return httpx.Response(503)
            self.residency[worker] = policy
            return httpx.Response(200)
        policy = self.residency[worker]
        return httpx.Response(
            200,
            json={
                "runtime": "om",
                "image_release": self.images.get(worker, IMAGE_RELEASE),
                "healthy": True,
                "free_bytes": 60,
                "models": [
                    {
                        "model_id": "a",
                        "version": "1",
                        "artifact_release": self.artifacts.get(
                            worker, ARTIFACT_RELEASE
                        ),
                        "residency": policy,
                        "availability": {
                            "resident": "ready",
                            "on_demand": "cold",
                            "disabled": "unavailable",
                        }[policy],
                        "cold_starts": self.cold_starts.get(worker, 0),
                    }
                ]
                if worker not in self.missing
                else [],
            },
        )


@pytest.fixture
def config(tmp_path: Path) -> GatewayConfig:
    """Build a two-worker managed service with a persistent local store."""
    return GatewayConfig(
        service=ServiceConfig.model_validate(
            {
                "workers": {name: f"http://{name}" for name in ("left", "right")},
                "worker_inventory": {
                    name: {
                        "runtime": "om",
                        "memory_bytes": 100,
                        "image_release": IMAGE_RELEASE,
                    }
                    for name in ("left", "right")
                },
                "state_db": tmp_path / "state.sqlite3",
            }
        ),
        models={"a": release()},
        placement={"a": Placement(version="1", worker="left")},
    )


def test_migration_warms_before_switch_and_retires_after_drain(
    config: GatewayConfig,
) -> None:
    """Keep existing requests assigned to their original worker during cutover."""

    async def scenario() -> None:
        """Exercise the migration with a concurrent route lease."""
        cluster = Cluster()
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(cluster.http)
        ) as client:
            controller = Controller(config, client)
            await controller.start()
            old = controller.acquire("a")
            assert old == ("a", "1", "left")
            change = Change(
                "a", Placement(version="1", worker="right"), "test migration"
            )
            assert await controller.apply(change)
            assert controller.acquire("a") == ("a", "1", "right")
            await controller.reconcile(controller.plan)
            assert cluster.residency == {"left": "resident", "right": "resident"}
            controller.release(old)
            await controller.reconcile(controller.plan)
            assert cluster.residency["left"] == "disabled"
            assert controller.store.latest(controller.deployment) == controller.plan

    asyncio.run(scenario())


def test_failed_warmup_preserves_old_route(config: GatewayConfig) -> None:
    """Roll back a failed migration before changing the active revision."""

    async def scenario() -> None:
        """Inject a target load error and check the active revision."""
        cluster = Cluster()
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(cluster.http)
        ) as client:
            controller = Controller(config, client)
            await controller.start()
            revision = controller.revision
            cluster.fail_right = True
            assert not await controller.apply(
                Change("a", Placement(version="1", worker="right"), "failure")
            )
            assert controller.revision == revision
            assert controller.acquire("a") == ("a", "1", "left")

    asyncio.run(scenario())


def test_failed_commit_rolls_back_target(
    config: GatewayConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Undo provisional residency if SQLite cannot persist the cutover."""

    def fail(_deployment: str, _plan: object, _reason: str) -> int:
        """Simulate a failed snapshot write."""
        raise sqlite3.OperationalError("disk failure")

    async def scenario() -> None:
        """Verify source and target state after the failed commit."""
        cluster = Cluster()
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(cluster.http)
        ) as client:
            controller = Controller(config, client)
            await controller.start()
            monkeypatch.setattr(controller.store, "activate", fail)
            with pytest.raises(sqlite3.OperationalError):
                await controller.apply(
                    Change("a", Placement(version="1", worker="right"), "failure")
                )
            assert controller.acquire("a") == ("a", "1", "left")
            assert cluster.residency["right"] == "disabled"

    asyncio.run(scenario())


@pytest.mark.parametrize("failed_target", [False, True])
def test_best_startup_reconciles_or_falls_back(
    config: GatewayConfig, failed_target: bool
) -> None:
    """Restore a verified plan when its model can warm on the target."""

    async def scenario() -> None:
        """Start twice with the same database and a fresh worker inventory."""
        cluster = Cluster()
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(cluster.http)
        ) as client:
            original = Controller(config, client)
            await original.start()
            await original.apply(
                Change("a", Placement(version="1", worker="right"), "test move")
            )
            original.store.evaluate(original.revision, "verified traffic", (0, 0.5, 0))
            await original.apply(
                Change(
                    "a", Placement(version="1", worker="left"), "latest unverified plan"
                )
            )
            cluster.residency = {"left": "disabled", "right": "disabled"}
            cluster.fail_right = failed_target
            cluster.controls.clear()
            config.service.startup_plan = "best"

            restored = Controller(config, client)
            await restored.start()
            assert ("right", "resident") in cluster.controls
            assert restored.acquire("a") == (
                "a",
                "1",
                "left" if failed_target else "right",
            )

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "change",
    [
        "artifact",
        "image",
        "stale_artifact",
        "stale_image",
        "missing_artifact",
        "missing_image",
    ],
)
def test_best_falls_back_when_release_identity_cannot_be_verified(
    config: GatewayConfig, change: str
) -> None:
    """Reject stored scores when declarations change or a worker cannot match them.

    Parameters
    ----------
    config
        Managed deployment with two eligible workers and a persistent store.
    change
        Declared or reported release identity to change before restarting.
    """

    async def scenario() -> None:
        """Save a best plan on the other card and restart with the selected change."""
        cluster = Cluster()
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(cluster.http)
        ) as client:
            original = Controller(config, client)
            await original.start()
            assert await original.apply(
                Change("a", Placement(version="1", worker="right"), "tested move")
            )
            original.store.evaluate(original.revision, "verified traffic", (0, 0.5, 0))

            if change == "artifact":
                config.models["a"].artifact_release = "test-artifact-2"
                cluster.artifacts = dict.fromkeys(cluster.residency, "test-artifact-2")
            elif change == "image":
                config.service.worker_inventory[
                    "right"
                ].image_release = "registry.example/worker:v2"
                cluster.images["right"] = "registry.example/worker:v2"
            elif change.endswith("artifact"):
                cluster.artifacts["right"] = (
                    None if change.startswith("missing") else "test-artifact-2"
                )
            else:
                cluster.images["right"] = (
                    None
                    if change.startswith("missing")
                    else "registry.example/worker:v2"
                )
            cluster.residency = {"left": "disabled", "right": "disabled"}
            cluster.controls.clear()
            config.service.startup_plan = "best"

            restored = Controller(config, client)
            assert (restored.deployment != original.deployment) == (
                change in {"artifact", "image"}
            )
            await restored.start()
            assert restored.acquire("a") == ("a", "1", "left")
            assert ("right", "resident") not in cluster.controls

    asyncio.run(scenario())


def test_best_rechecks_all_release_identities_after_warmup(
    config: GatewayConfig,
) -> None:
    """Recheck a replica that was already ready while another replica warmed.

    Parameters
    ----------
    config
        Managed deployment with two eligible workers and a persistent store.
    """

    async def scenario() -> None:
        """Change the first worker's release while restoring the second worker."""
        cluster = Cluster()
        restoring = False

        def http(request: httpx.Request) -> httpx.Response:
            """Change the image identity of the already warm replica during recovery.

            Parameters
            ----------
            request
                Worker status or residency request.

            Returns
            -------
            httpx.Response
                Response from the simulated worker cluster.
            """
            if restoring and request.method == "PUT" and request.url.host == "right":
                cluster.images["left"] = "registry.example/worker:v2"
            return cluster.http(request)

        async with httpx.AsyncClient(transport=httpx.MockTransport(http)) as client:
            original = Controller(config, client)
            await original.start()
            assert await original.apply(
                Change(
                    "a",
                    Placement(version="1", worker="left", replicas=("right",)),
                    "tested replica",
                )
            )
            original.store.evaluate(original.revision, "verified traffic", (0, 0.5, 0))
            cluster.residency["right"] = "disabled"
            config.service.startup_plan = "best"
            restoring = True

            restored = Controller(config, client)
            await restored.start()
            assert restored.plan == config.placement
            assert cluster.residency["right"] == "disabled"

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "unverified", ["warmup", "artifact", "image", "window", "legacy"]
)
def test_best_requires_every_planned_replica(
    config: GatewayConfig, unverified: str
) -> None:
    """Record a verified plan only when every planned replica is available.

    Parameters
    ----------
    config
        Gateway with two eligible workers and a persistent score store.
    unverified
        Condition that prevents the second replica's verification.
    """
    config.placement["a"].replicas = ("right",)
    if unverified == "legacy":
        config.models["a"].artifact_release = None

    async def scenario() -> None:
        """Recover the second replica between two otherwise comparable windows."""
        cluster = Cluster()
        cluster.fail_right = unverified == "warmup"
        if unverified == "artifact":
            cluster.artifacts["right"] = None
        if unverified == "image":
            cluster.images["right"] = "registry.example/worker:v2"
        if unverified == "legacy":
            cluster.artifacts = dict.fromkeys(cluster.residency)
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(cluster.http)
        ) as client:
            controller = Controller(config, client)
            await controller.start()
            assert controller.availability("a") == "ready"
            if unverified == "window":
                cluster.images["right"] = "registry.example/worker:v2"
                await controller.refresh()
                cluster.images.clear()
                await controller.refresh()
            for _ in range(3):
                controller.observe("a", 0.3, True, 100)
            await controller.evaluate()
            assert controller.store.best(controller.deployment) is None
            if unverified == "legacy":
                return

            cluster.fail_right = False
            cluster.artifacts.clear()
            cluster.images.clear()
            await controller.refresh()
            assert await controller.reconcile(controller.plan)
            await controller.evaluate()
            for _ in range(3):
                controller.observe("a", 0.3, True, 100)
            await controller.evaluate()
            assert controller.store.best(controller.deployment) == controller.plan

    asyncio.run(scenario())


def test_first_window_counts_cold_starts(
    config: GatewayConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Subtract the startup counter snapshot from the first scored window.

    Parameters
    ----------
    config
        Gateway and worker addresses used for the measured placement.
    monkeypatch
        Record the score passed to the placement store.
    """
    config.placement["a"].residency = "on_demand"

    async def scenario() -> None:
        """Observe two new cold starts after the initial route is activated."""
        cluster = Cluster()
        cluster.cold_starts["left"] = 5
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(cluster.http)
        ) as client:
            controller = Controller(config, client)
            score = Mock()
            monkeypatch.setattr(controller.store, "evaluate", score)
            await controller.start()
            cluster.cold_starts["left"] = 7
            await controller.refresh()
            for _ in range(3):
                controller.observe("a", 0.3, True, 100)
            await controller.evaluate()
            score.assert_called_once()
            assert score.call_args.args[2] == (0, 0.3, pytest.approx(2 / 3))

    asyncio.run(scenario())


@pytest.mark.parametrize("enabled", [False, True])
def test_periodic_scheduler_applies_only_enabled_sustained_changes(
    config: GatewayConfig, enabled: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Simulate enough sustained queue pressure to add a real route replica."""
    config.service.auto_schedule = enabled
    config.service.workers["empty"] = AnyHttpUrl("http://empty")
    config.service.worker_inventory["empty"] = WorkerCapacity(
        runtime="om", memory_bytes=100
    )

    async def scenario() -> None:
        """Feed two measured high-traffic windows into the controller."""
        cluster = Cluster()
        cluster.residency["empty"] = "disabled"
        cluster.missing.add("empty")
        timestamp = 100.0
        monkeypatch.setattr(controller_module, "monotonic", lambda: timestamp)
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(cluster.http)
        ) as client:
            controller = Controller(config, client)
            await controller.start()
            revision = controller.revision
            for window in range(2):
                timestamp += 1
                for _ in range(16):
                    controller.observe("a", 0.95, True, 1024, queued=0.2)
                await controller.evaluate()
                if window == 0:
                    assert controller.revision == revision
                    assert not controller.plan["a"].replicas
            assert controller.plan["a"].replicas == (("right",) if enabled else ())
            assert (controller.revision > revision) is enabled
            assert controller.store.latest(controller.deployment) == controller.plan
            if enabled:
                assert [controller.acquire("a"), controller.acquire("a")] == [
                    ("a", "1", "left"),
                    ("a", "1", "right"),
                ]

    asyncio.run(scenario())
