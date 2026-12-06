from collections import deque
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

from kernel import Array, DynamicTopologyKernel, Rng, entropy_bits, flow_stats, sample_rows, spectral_mixing_time

AT_NODE, IN_TRANSIT = 0, 1
METRICS = (
    "tick", "mean_entropy", "mixing_time", "active_transit_pct", "edge_current_norm",
    "entropy_production", "mean_opportunity_cost", "stale_flow_share",
)
Ints = NDArray[np.int64]


class Ensemble(TypedDict):
    mean_entropy: float
    mixing_time: float
    expected_edge_flow: Array
    expected_edge_current: Array
    edge_current_norm: float
    entropy_production: float
    irreversible_flux: float


class PopulationSimulator:
    """K agents moving through the kernel with transit delays and dwell times.

    Agents on a sink node (no outbound edges) return to node 0 after a short dwell,
    so directed topologies keep circulating.
    """

    def __init__(
        self,
        kernel: DynamicTopologyKernel,
        K: int,
        time_multiplier: float = 5.0,
        node_rewards: Array | None = None,
        dwell_range: tuple[int, int] = (20, 60),
        sink_dwell_range: tuple[int, int] = (10, 25),
        rng: Rng | None = None,
    ) -> None:
        N = kernel.topo.N
        self.kernel = kernel
        self.K = K
        self.time_multiplier = time_multiplier
        self.dwell_range = dwell_range
        self.sink_dwell_range = sink_dwell_range
        self._rng: Rng = rng if rng is not None else np.random.mtrand._rand
        self.state = np.zeros(K, dtype=np.int64)
        self.current_node = np.zeros(K, dtype=np.int64)
        self.target_node = np.zeros(K, dtype=np.int64)
        self.ticks_remaining = np.zeros(K, dtype=np.int64)
        self.telemetries = np.zeros((K, kernel.topo.F))
        self.telemetries[:, 0] = 1.0
        self.node_rewards: Array | None = None
        self.last_memory_update: dict[str, object] | None = None
        self._sink_mask = ~kernel.topo.adjacency_mask.any(axis=1)
        self.total_node_visits = np.zeros(N, dtype=np.int64)
        self.total_edge_crossings = np.zeros((N, N), dtype=np.int64)
        self.tick_count = 0
        self._metric_history: dict[str, deque[float]] = {key: deque(maxlen=2048) for key in METRICS}
        if node_rewards is not None:
            self.set_node_rewards(node_rewards)

    def _randint(self, bounds: tuple[int, int], size: int) -> Ints:
        if isinstance(self._rng, np.random.Generator):
            return self._rng.integers(bounds[0], bounds[1], size=size)
        return self._rng.randint(bounds[0], bounds[1], size=size)

    def set_population(self, groups: list[tuple[float, list[float]]]) -> None:
        """groups: [(share, telemetry), ...]; e.g. [(0.4, [1,0,0]), (0.6, [0,1,0])]."""
        start = 0
        for share, raw in groups:
            end = min(start + max(int(self.K * share), 0), self.K)
            tel = np.array(raw, dtype=np.float64)
            norm = np.linalg.norm(tel)
            self.telemetries[start:end] = tel / norm if norm > 0 else tel
            self.state[start:end] = AT_NODE
            self.current_node[start:end] = 0
            self.ticks_remaining[start:end] = 0
            start = end

    def reset_history(self) -> None:
        self.total_node_visits[:] = 0
        self.total_edge_crossings[:] = 0
        self.tick_count = 0
        for values in self._metric_history.values():
            values.clear()

    def set_node_rewards(self, rewards: Array) -> None:
        """Per-node realized rewards for reward-gated and adaptive-eta memory laws."""
        N = self.kernel.topo.N
        rewards = np.asarray(rewards, dtype=np.float64)
        if rewards.shape != (N,):
            raise ValueError(f"rewards must have shape ({N},). Got {rewards.shape}")
        if not np.all(np.isfinite(rewards)):
            raise ValueError("rewards must be finite")
        self.node_rewards = rewards.copy()

    def _apply_memory_law(self, completed_traffic: Array) -> None:
        mode = self.kernel.memory_law_state()["mode"]
        if mode in ("reward_gated", "adaptive_eta") and self.node_rewards is None:
            raise ValueError(f"memory law {mode!r} requires simulator.node_rewards")
        if mode == "static":
            self.last_memory_update = {"mode": "static"}
            return
        self.last_memory_update = self.kernel.memory_law_step(completed_traffic, node_reward=self.node_rewards)

    def _record_metrics(self, active_transit: int) -> None:
        diag = self._ensemble_diagnostics()
        opp = self.kernel._last_opportunity
        values = {
            "tick": self.tick_count,
            "mean_entropy": diag["mean_entropy"],
            "mixing_time": -1.0 if np.isinf(diag["mixing_time"]) else diag["mixing_time"],
            "active_transit_pct": active_transit / max(self.K, 1),
            "edge_current_norm": diag["edge_current_norm"],
            "entropy_production": diag["entropy_production"],
            "mean_opportunity_cost": 0.0 if opp is None else opp["mean_opportunity_cost"],
            "stale_flow_share": 0.0 if opp is None else opp["stale_flow_share"],
        }
        for key, value in values.items():
            self._metric_history[key].append(value)

    def get_metric_history(self) -> dict[str, list[float]]:
        return {key: list(values) for key, values in self._metric_history.items()}

    def _ensemble_diagnostics(self) -> Ensemble:
        """Diagnostics over the actual telemetry population, not the mean telemetry."""
        N = self.kernel.topo.N
        if self.K <= 0:
            zeros = np.zeros((N, N))
            return Ensemble(
                mean_entropy=0.0, mixing_time=float("inf"), expected_edge_flow=zeros,
                expected_edge_current=zeros, edge_current_norm=0.0, entropy_production=0.0, irreversible_flux=0.0,
            )
        P_all = self.kernel.transition_matrix_batch(self.telemetries, step=self.tick_count)
        rows = P_all[np.arange(self.K), self.current_node, :]
        flow = np.zeros((N, N))
        np.add.at(flow, self.current_node, rows)
        flow /= self.K
        stats = flow_stats(flow)
        return Ensemble(
            mean_entropy=float(np.mean(entropy_bits(rows))),
            mixing_time=spectral_mixing_time(P_all.mean(axis=0)),
            expected_edge_flow=flow,
            expected_edge_current=stats["edge_current"],
            edge_current_norm=float(np.linalg.norm(stats["edge_current"], ord="fro")),
            entropy_production=stats["entropy_production"],
            irreversible_flux=stats["irreversible_flux"],
        )

    def _arrive(self, completed_traffic: Array) -> None:
        """Agents whose transit ends arrive, get a dwell time and feedback from the node."""
        in_transit = self.state == IN_TRANSIT
        self.ticks_remaining[in_transit] -= 1
        arrived = np.where(in_transit & (self.ticks_remaining <= 0))[0]
        if len(arrived) == 0:
            return
        prev, dest = self.current_node[arrived].copy(), self.target_node[arrived]
        self.state[arrived] = AT_NODE
        self.current_node[arrived] = dest
        np.add.at(self.total_edge_crossings, (prev, dest), 1)
        np.add.at(completed_traffic, (prev, dest), 1.0)
        np.add.at(self.total_node_visits, dest, 1)
        self.ticks_remaining[arrived] = self._randint(self.dwell_range, len(arrived))
        features = self.kernel.topo.node_features[dest]
        self.telemetries[arrived] = self.kernel.feedback(self.telemetries[arrived], features)

    def _depart(self) -> None:
        """Agents whose dwell ends pick a next node; agents on sinks return to node 0."""
        at_node = self.state == AT_NODE
        self.ticks_remaining[at_node] -= 1
        ready = np.where(at_node & (self.ticks_remaining <= 0))[0]
        if len(ready) == 0:
            return
        here = self.current_node[ready]
        rows = self.kernel.transition_matrix_batch(self.telemetries[ready], step=0)[np.arange(len(ready)), here, :]
        nxt = sample_rows(rows, self._rng.random((len(ready), 1)))
        isolated = rows.sum(axis=1) < 1e-12
        stuck = isolated & self._sink_mask[here]
        if np.any(stuck):
            nxt[stuck] = 0
            self.ticks_remaining[ready[stuck]] = self._randint(self.sink_dwell_range, int(stuck.sum()))
        else:
            nxt[isolated] = here[isolated]
        moving = nxt != here
        movers, dest = ready[moving], nxt[moving]
        self.state[movers] = IN_TRANSIT
        self.target_node[movers] = dest
        distances = self.kernel.topo.distance_matrix[self.current_node[movers], dest]
        distances = np.where(np.isposinf(distances), 10.0, distances)
        self.ticks_remaining[movers] = np.maximum(1, (distances * self.time_multiplier).astype(int))

    def tick(self) -> dict[str, object]:
        """Advance one tick: arrivals, memory law on completed traffic, departures, decay."""
        N = self.kernel.topo.N
        completed_traffic = np.zeros((N, N))
        self._arrive(completed_traffic)
        self._apply_memory_law(completed_traffic)
        self._depart()
        moving = np.where(self.state == IN_TRANSIT)[0]
        edge_counts = np.zeros((N, N), dtype=int)
        np.add.at(edge_counts, (self.current_node[moving], self.target_node[moving]), 1)
        self.kernel.tick_decay()
        self.tick_count += 1
        self._record_metrics(len(moving))
        return {
            "node_counts": np.bincount(self.current_node[self.state == AT_NODE], minlength=N).tolist(),
            "edge_counts": edge_counts.tolist(),
            "active_transit": len(moving),
            "active_stationary": self.K - len(moving),
            "tick": self.tick_count,
            "memory_update": self.last_memory_update,
        }

    def get_report_snapshot(self) -> dict[str, object]:
        kernel, topo = self.kernel, self.kernel.topo
        N, labels = topo.N, topo.labels
        elapsed = max(self.tick_count, 1)
        visits = self.total_node_visits
        occupancy = np.bincount(self.current_node[self.state == AT_NODE], minlength=N)

        def roi(inbound: Array) -> list[float]:
            values: list[float] = np.where(inbound > 0, visits / (inbound * elapsed + 1e-9), 0.0).tolist()
            return values

        beta_roi, friction_roi = roi(kernel._beta.mean(axis=0)), roi(kernel._sponsor_friction.mean(axis=0))
        ensemble = self._ensemble_diagnostics()
        return {
            "topology": {
                "labels": labels, "N": N, "F": topo.F,
                "undirected": bool(np.allclose(topo.distance_matrix, topo.distance_matrix.T, equal_nan=True)),
            },
            "simulation": {
                "K": self.K,
                "tick_count": self.tick_count,
                "active_transit": int(np.sum(self.state == IN_TRANSIT)),
                "active_stationary": int(np.sum(self.state == AT_NODE)),
                "mean_telemetry": self.telemetries.mean(axis=0).tolist(),
            },
            "ensemble_diagnostics": {
                **jsonable(dict(ensemble)),
                "mixing_time": -1.0 if np.isinf(ensemble["mixing_time"]) else ensemble["mixing_time"],
            },
            "node_analytics": [
                {
                    "label": labels[i],
                    "current_occupancy": int(occupancy[i]),
                    "total_visits": int(visits[i]),
                    "visit_rate_per_tick": round(float(visits[i]) / elapsed / self.K, 6),
                    "beta_roi": round(beta_roi[i], 4),
                    "friction_roi": round(friction_roi[i], 4),
                }
                for i in range(N)
            ],
            "edge_analytics": [
                {
                    "from": labels[i],
                    "to": labels[j],
                    "total_crossings": int(self.total_edge_crossings[i, j]),
                    "flow_per_tick": round(float(self.total_edge_crossings[i, j]) / elapsed, 4),
                }
                for i, j in np.argwhere(topo.adjacency_mask)
            ],
            "sponsorship": {
                "beta_tensor": kernel._beta.tolist(),
                "friction_tensor": kernel._sponsor_friction.tolist(),
                "sponsor_decay": kernel._sponsor_decay,
                "temperature": kernel.temperature,
            },
            "memory_law": {
                "state": jsonable(kernel.memory_law_state()),
                "last_update": self.last_memory_update,
                "node_rewards": None if self.node_rewards is None else self.node_rewards.tolist(),
            },
        }


def jsonable(value: dict[str, object]) -> dict[str, object]:
    """Convert numpy arrays (also one level down in dicts) to lists."""

    def convert(v: object) -> object:
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, dict):
            return {k: convert(x) for k, x in v.items()}
        return v

    return {k: convert(v) for k, v in value.items()}
