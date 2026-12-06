import time
from dataclasses import dataclass, field

from adapters import ADAPTERS, DomainAdapter
from kernel import DynamicTopologyKernel
from simulator import PopulationSimulator

DEFAULT_SESSION_ID = "default"


@dataclass
class SessionState:
    session_id: str
    kernel: DynamicTopologyKernel
    sim: PopulationSimulator
    adapter: DomainAdapter
    last_access: float = field(default_factory=time.monotonic)


def neutral_simulator(kernel: DynamicTopologyKernel, K: int, time_multiplier: float) -> PopulationSimulator:
    sim = PopulationSimulator(kernel, K=K, time_multiplier=time_multiplier)
    F = kernel.topo.F
    sim.set_population([(1.0, [1.0 / F] * F)])
    return sim


def build_session(adapter: DomainAdapter, session_id: str = DEFAULT_SESSION_ID) -> SessionState:
    kernel = adapter.build_kernel()
    return SessionState(session_id, kernel, neutral_simulator(kernel, 1000, adapter.time_multiplier), adapter)


def custom_adapter(
    nodes: dict[str, list[float]], edges: list[tuple[str, str, float]], undirected: bool
) -> DomainAdapter:
    F = len(next(iter(nodes.values())))
    return DomainAdapter(
        key="custom", name="Custom", description="User-defined topology", icon="🔧", accent="#7a82a0",
        undirected=undirected, nodes=nodes, edges=edges,
        feature_labels=[f"Feature {i}" for i in range(F)],
        intent_presets={"Neutral": [1.0 / F] * F},
        node_biases={},
    )


class SessionManager:
    """In-memory sessions; non-default sessions expire after ttl_seconds idle."""

    def __init__(self, ttl_seconds: int = 30 * 60) -> None:
        self.ttl_seconds = ttl_seconds
        self._sessions = {DEFAULT_SESSION_ID: build_session(ADAPTERS["mall"])}

    def get(self, session_id: str = DEFAULT_SESSION_ID) -> SessionState:
        if session_id not in self._sessions:
            self._sessions[session_id] = build_session(ADAPTERS["mall"], session_id)
        return self.put(self._sessions[session_id])

    def put(self, state: SessionState) -> SessionState:
        state.last_access = time.monotonic()
        self._sessions[state.session_id] = state
        return state

    def all_active(self) -> list[SessionState]:
        now = time.monotonic()
        self._sessions = {
            sid: s for sid, s in self._sessions.items()
            if sid == DEFAULT_SESSION_ID or now - s.last_access <= self.ttl_seconds
        }
        return list(self._sessions.values())
