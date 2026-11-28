"""Generate reproducible placement decisions from measured resource profiles."""

from dataclasses import dataclass
from typing import Literal

from inference_server.api.config import (
    ModelProfile,
    ModelRelease,
    Placement,
    WorkerCapacity,
)

type Plan = dict[str, Placement]


@dataclass(frozen=True)
class Change:
    """Describe one candidate layout change and why it is useful."""

    model: str
    placement: Placement
    reason: str


def profiles_for(models: dict[str, ModelRelease]) -> dict[str, ModelProfile]:
    """Require a measured profile for each model before planning."""
    profiles = {}
    for name, model in models.items():
        if model.profile is None:
            raise ValueError(f"Missing resource profile for {name!r}")
        profiles[name] = model.profile
    return profiles


def candidates(profile: ModelProfile, workers: dict[str, WorkerCapacity]) -> list[str]:
    """Select workers compatible with a model's runtime and dependencies."""
    return [
        name
        for name, worker in sorted(workers.items())
        if worker.runtime == profile.runtime
        and (not profile.compatible_workers or name in profile.compatible_workers)
    ]


def startup_order(names: list[str], profiles: dict[str, ModelProfile]) -> list[str]:
    """Load models with the largest temporary allocations first."""
    return sorted(
        names,
        key=lambda name: (
            profiles[name].resident_bytes - profiles[name].load_bytes,
            name,
        ),
    )


def fits(
    plan: Plan, profiles: dict[str, ModelProfile], workers: dict[str, WorkerCapacity]
) -> bool:
    """Check warmup peaks and shared execution workspace on each device."""
    for name, placement in plan.items():
        if not set(placement.workers) <= set(candidates(profiles[name], workers)):
            return False
    for worker, capacity in workers.items():
        resident = []
        cold = []
        for name, placement in plan.items():
            if worker in placement.workers:
                (resident if placement.residency == "resident" else cold).append(name)
        committed = 0
        workspace = max(
            (profiles[name].workspace_bytes for name in resident), default=0
        )
        usable = capacity.memory_bytes - capacity.headroom_bytes
        for name in startup_order(resident, profiles):
            if committed + profiles[name].load_bytes > usable:
                return False
            committed += profiles[name].resident_bytes
        if committed + workspace > usable:
            return False
        for name in cold:
            profile = profiles[name]
            if (
                committed
                + max(
                    profile.load_bytes,
                    profile.resident_bytes + max(workspace, profile.workspace_bytes),
                )
                > usable
            ):
                return False
    return True


def initial_plan(
    models: dict[str, ModelRelease], workers: dict[str, WorkerCapacity]
) -> Plan:
    """Place measured models on compatible workers and report infeasible models."""
    profiles = profiles_for(models)
    eligible = {
        name: candidates(profile, workers) for name, profile in profiles.items()
    }
    names = sorted(
        models,
        key=lambda name: (len(eligible[name]), -profiles[name].resident_bytes, name),
    )

    def promote(plan: Plan) -> Plan:
        """Use remaining capacity to warm models in the proposed plan."""
        for name in names:
            resident = plan[name].model_copy(update={"residency": "resident"})
            if fits({**plan, name: resident}, profiles, workers):
                plan[name] = resident
        return plan

    missing: list[str] = []
    for cold_first in (False, True):
        plan: Plan = {}
        load = dict.fromkeys(workers, 0.0)
        missing = []
        for name in names:
            policies: tuple[Literal["resident", "on_demand"], ...] = (
                "resident",
                "on_demand",
            )
            if profiles[name].deadline_seconds is not None:
                policies = ("resident",)
            elif cold_first:
                policies = ("on_demand",)
            placements = (
                Placement(version=models[name].version, worker=worker, residency=policy)
                for policy in policies
                for worker in sorted(eligible[name], key=lambda key: (load[key], key))
            )
            chosen = next(
                (p for p in placements if fits({**plan, name: p}, profiles, workers)),
                None,
            )
            if chosen is None:
                missing.append(name)
                continue
            plan[name] = chosen
            load[chosen.worker] += (
                profiles[name].estimated_rps * profiles[name].service_seconds
            )
        if not missing:
            return promote(plan)
    retries = 10_000

    def repack(index: int, partial: Plan) -> Plan | None:
        """Explore alternate worker assignments within a bounded search."""
        nonlocal retries
        if index == len(names):
            return partial
        name = names[index]
        policy = (
            "resident" if profiles[name].deadline_seconds is not None else "on_demand"
        )
        for worker in eligible[name]:
            if retries <= 0:
                break
            retries -= 1
            placement = Placement(
                version=models[name].version, worker=worker, residency=policy
            )
            proposed = {**partial, name: placement}
            if (
                fits(proposed, profiles, workers)
                and (solution := repack(index + 1, proposed)) is not None
            ):
                return solution
        return None

    alternative = repack(0, {})
    if alternative is not None:
        return promote(alternative)
    raise ValueError(f"No feasible placement found for {', '.join(missing)}")


def utilization(
    plan: Plan, demand: dict[str, float], workers: dict[str, WorkerCapacity]
) -> dict[str, float]:
    """Estimate serialized execution load, sharing work across replicas."""
    load = dict.fromkeys(workers, 0.0)
    for name, placement in plan.items():
        share = demand.get(name, 0) / len(placement.workers)
        for worker in placement.workers:
            load[worker] += share
    return load


def suggest(
    plan: Plan,
    profiles: dict[str, ModelProfile],
    workers: dict[str, WorkerCapacity],
    demand: dict[str, float],
    cool: set[str],
    cold_starts: dict[str, int],
    pressure: set[str],
    *,
    targets: dict[str, set[str]],
) -> Change | None:
    """Propose one useful move, replica, or residency adjustment."""
    current = utilization(plan, demand, workers)
    busiest = max(current.values(), default=0)
    best: Change | None = None
    best_load = busiest - 0.08
    for name in sorted(plan, key=lambda key: (-demand.get(key, 0), key)):
        if name in cool:
            continue
        placement, profile = plan[name], profiles[name]
        if (
            placement.residency == "on_demand"
            and cold_starts.get(name, 0) >= 2
            and placement.worker in targets[name]
        ):
            resident = placement.model_copy(update={"residency": "resident"})
            if fits({**plan, name: resident}, profiles, workers):
                return Change(name, resident, "repeated cold starts")
        if (
            placement.residency == "resident"
            and profile.deadline_seconds is None
            and placement.worker in pressure
            and demand.get(name, 0) == 0
            and len(placement.workers) == 1
        ):
            cold = placement.model_copy(update={"residency": "on_demand"})
            if fits({**plan, name: cold}, profiles, workers):
                return Change(name, cold, "idle model on a memory-constrained card")
        if busiest < 0.85 or placement.residency == "on_demand":
            continue
        for worker in candidates(profile, workers):
            if worker in placement.workers or worker not in targets[name]:
                continue
            if demand.get(name, 0) > 0.85 and len(placement.workers) == 1:
                candidate = placement.model_copy(update={"replicas": (worker,)})
                reason = "replicate a sustained high-load model"
            else:
                candidate = placement.model_copy(update={"worker": worker})
                reason = "rebalance sustained execution load"
            changed = {**plan, name: candidate}
            if not fits(changed, profiles, workers):
                continue
            proposed_load = max(
                utilization(changed, demand, workers).values(), default=0
            )
            if proposed_load < best_load:
                best = Change(name, candidate, reason)
                best_load = proposed_load
    return best
