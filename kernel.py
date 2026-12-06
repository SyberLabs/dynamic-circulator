"""Dynamic Circulator kernel: telemetry-conditioned routing over a weighted graph.

    alignment_j = a · N_j + b_j
    W_ij        = alpha·D_ij − beta_ij·alignment_j − S_ij
    P_i:        = softmax over admissible j of −softplus_floor(W_ij) / tau

After a move the visited node's features feed back into the agent's telemetry.
Optional layers: edge learning (UCB / EXP3-IX) and a preference-memory law.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Literal, NoReturn, TypedDict

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
Mask = NDArray[np.bool_]
Rng = np.random.Generator | np.random.RandomState
FeedbackFn = Callable[[Array, Array], Array]
EdgeMode = Literal["static", "ucb", "exp3"]
MemoryMode = Literal["static", "traffic", "reward_gated", "adaptive_eta"]
Channel = Literal["friction", "beta"]


def assert_never(value: NoReturn) -> NoReturn:
    raise AssertionError(f"unhandled variant: {value!r}")


def _checked(
    name: str, value: object, shape: tuple[int, ...], *, non_negative: bool = False
) -> Array:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != shape:
        raise ValueError(f"{name} must have shape {shape}. Got {arr.shape}")
    if not np.all(np.isfinite(arr)) or (non_negative and np.any(arr < 0)):
        suffix = " and non-negative" if non_negative else ""
        raise ValueError(f"{name} must be finite{suffix}")
    return arr


def _require_choice(name: str, value: str, options: tuple[str, ...]) -> None:
    if value not in options:
        raise ValueError(f"{name} must be one of {options}. Got {value!r}")


def masked_softmax(scores: Array, neg_inf_mask: Array, tau: float) -> Array:
    """Row softmax of scores/tau over the last axis; masked entries get 0."""
    logits = scores / tau + neg_inf_mask
    row_max = np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(logits - np.where(np.isfinite(row_max), row_max, 0.0))
    sums = np.sum(exp, axis=-1, keepdims=True)
    return exp / np.where(sums > 0, sums, 1.0)


def entropy_bits(P: Array) -> Array:
    """Shannon entropy (bits) of each distribution along the last axis."""
    safe = np.where(P > 0, P, 1.0)
    return -np.sum(np.where(P > 0, P * np.log2(safe), 0.0), axis=-1)


def spectral_mixing_time(P: Array) -> float:
    """Heuristic 1 / (1 - |lambda_2|); inf when there is no spectral gap."""
    mags = np.sort(np.abs(np.linalg.eigvals(P)))[::-1]
    if len(mags) < 2 or 1.0 - mags[1] < 1e-12:
        return float("inf")
    return float(1.0 / (1.0 - mags[1]))


class FlowStats(TypedDict):
    edge_current: Array
    entropy_production: float
    irreversible_flux: float


def flow_stats(flux: Array, eps: float = 1e-12) -> FlowStats:
    """Circulation, finite entropy production and one-way mass of an edge flux."""
    reverse = flux.T
    both = (flux > eps) & (reverse > eps)
    one_way = (flux > eps) & (reverse <= eps)
    return {
        "edge_current": flux - reverse,
        "entropy_production": 0.5 * float(np.sum(flux[both] * np.log(flux[both] / reverse[both]))),
        "irreversible_flux": float(np.sum(flux[one_way])),
    }


def sample_rows(rows: Array, u: Array) -> NDArray[np.intp]:
    """Inverse-CDF sample one column per row; u has shape (K, 1)."""
    return np.argmax(np.cumsum(rows, axis=1) >= u, axis=1)


def _absorb_dangling(P: Array) -> Array:
    dangling = P.sum(axis=1) < 1e-12
    P[dangling, :] = 0.0
    P[dangling, dangling] = 1.0
    return P


def _relax(tensor: Array, baseline: Array, keep: Array | float, deposit: Array | float) -> Array:
    return baseline + (tensor - baseline) * keep + deposit


@dataclass
class Topology:
    node_features: Array
    distance_matrix: Array
    labels: list[str]
    adjacency_mask: Mask = field(init=False)

    def __post_init__(self) -> None:
        D = self.distance_matrix
        self.adjacency_mask = (D > 0) & (np.inf > D)
        np.fill_diagonal(self.adjacency_mask, False)

    @property
    def N(self) -> int:
        return len(self.labels)

    @property
    def F(self) -> int:
        return int(self.node_features.shape[1])


@dataclass
class AgentState:
    telemetry: Array
    position: int
    history: list[int] = field(default_factory=list)
    step_count: int = 0

    def __post_init__(self) -> None:
        self.history = [self.position]


@dataclass(frozen=True)
class EdgeLearning:
    mode: Literal["ucb", "exp3"]
    policy: Literal["additive", "arbitrated"]
    reward_gain: float
    uncertainty_gain: float
    ucb_c: float
    initial_reward: float
    context_centroids: Array | None
    policy_mix_min: float
    policy_mix_max: float
    policy_uncertainty_scale: float
    policy_temperature: float
    policy_reliability: Literal["none", "centroid_margin"]
    policy_reliability_floor: float
    policy_reliability_scale: float
    exp3_gamma: float
    exp3_eta: float
    exp3_ix: float


@dataclass
class _EdgeLearner:
    """Edge-learning config plus per-context statistics (context axis C=1 when not contextual)."""

    cfg: EdgeLearning
    mask: Mask
    neg_inf_mask: Array
    reward: Array
    count: Array
    source: Array
    weight: Array
    last_mix: Array | None = None
    last_reliability: Array | None = None

    def contexts(self, tel: Array) -> NDArray[np.intp]:
        c = self.cfg.context_centroids
        if c is None:
            return np.zeros(len(tel), dtype=np.intp)
        return np.argmax(tel @ c.T, axis=1)

    def slot(self, context_index: int | None) -> int:
        c = self.cfg.context_centroids
        if c is None:
            if context_index is not None:
                raise ValueError("context_index requires contextual edge learning")
            return 0
        if context_index is None or not 0 <= int(context_index) < len(c):
            raise ValueError("contextual edge learning requires a valid context_index")
        return int(context_index)

    def uncertainty(self) -> Array:
        if self.cfg.mode == "exp3":
            return np.zeros_like(self.count)
        bonus = self.cfg.ucb_c * np.sqrt(np.log1p(self.source)[:, :, np.newaxis] / (1.0 + self.count))
        return np.where(self.mask, bonus, 0.0)

    def potential(self) -> Array:
        cfg = self.cfg
        match cfg.mode:
            case "ucb":
                p = cfg.reward_gain * self.reward + cfg.uncertainty_gain * self.uncertainty()
            case "exp3":
                p = np.log(np.maximum(self.weight, 1e-12))
            case _:
                assert_never(cfg.mode)
        return np.where(self.mask, p, 0.0)

    def reliability(self, tel: Array) -> Array:
        cfg, c = self.cfg, self.cfg.context_centroids
        if c is None or cfg.policy_reliability == "none":
            return np.ones(len(tel))
        scores = tel @ c.T
        if scores.shape[1] == 1:
            margin = np.maximum(scores[:, 0], 0.0)
        else:
            top2 = np.sort(scores, axis=1)[:, -2:]
            margin = np.maximum(top2[:, 1] - top2[:, 0], 0.0)
        floor = cfg.policy_reliability_floor
        scale = max(cfg.policy_reliability_scale, 1e-12)
        return np.clip(floor + (1.0 - floor) * margin / (margin + scale), floor, 1.0)

    def arbitrate(self, P: Array, tel: Array) -> Array:
        """Blend the kernel lane P (K,N,N) with the learned-policy lane, per source row."""
        cfg = self.cfg
        ctx = self.contexts(tel)
        candidate = masked_softmax(self.potential()[ctx], self.neg_inf_mask, max(cfg.policy_temperature, 1e-8))
        if cfg.mode == "exp3":
            uniform = self.mask / np.maximum(self.mask.sum(axis=1, keepdims=True), 1.0)
            candidate = (1.0 - cfg.exp3_gamma) * candidate + cfg.exp3_gamma * uniform
            signal = np.ones(P.shape[:2])
        else:
            signal = self.uncertainty()[ctx].sum(axis=2) / np.maximum(self.mask.sum(axis=1), 1)
        lo, hi = cfg.policy_mix_min, cfg.policy_mix_max
        scale = max(cfg.policy_uncertainty_scale, 1e-12)
        reliability = self.reliability(tel)[:, np.newaxis]
        mix = np.clip(lo + (hi - lo) * signal / (signal + scale), lo, hi) * reliability
        self.last_mix = mix
        self.last_reliability = np.broadcast_to(reliability, mix.shape).copy()
        return (1.0 - mix[..., np.newaxis]) * P + mix[..., np.newaxis] * candidate

    def exp3_update(self, weight: Array, realized: Array, traffic: Array) -> Array:
        """EXP3-IX: gain = r / (p_hat + ix) on traffic support, rows renormalized to max 1."""
        row_mass = traffic.sum(axis=1, keepdims=True)
        p_hat = np.where(row_mass > 0, traffic / np.maximum(row_mass, 1e-12), 0.0)
        gain = np.where(traffic > 0, realized / (p_hat + self.cfg.exp3_ix), 0.0)
        # Update and renormalize in log space so a large gain cannot overflow to inf/inf = NaN.
        # Rows with no edges are all -inf; ignore the log(0) and -inf - -inf warnings they raise.
        with np.errstate(divide="ignore", invalid="ignore"):
            log_w = np.where(self.mask, np.log(weight) + self.cfg.exp3_eta * gain, -np.inf)
            row_max = log_w.max(axis=1, keepdims=True)
            shifted = np.where(np.isfinite(row_max), log_w - row_max, -np.inf)
        return np.where(self.mask, np.exp(shifted), 0.0)

    def update(self, c: int, traffic: Array, realized: Array) -> None:
        prev, reward = self.count[c].copy(), self.reward[c]
        total = prev + traffic
        mean = np.where(total > 0, (reward * prev + realized * traffic) / np.maximum(total, 1e-12), reward)
        self.reward[c] = np.where(self.mask, mean, 0.0)
        self.count[c] = total
        self.source[c] += traffic.sum(axis=1)
        if self.cfg.mode == "exp3":
            self.weight[c] = self.exp3_update(self.weight[c], realized, traffic)

    def state(self) -> dict[str, object]:
        contextual = self.cfg.context_centroids is not None

        def stats(a: Array) -> Array:
            return a.copy() if contextual else a[0].copy()

        def last(a: Array | None) -> Array | None:
            return None if a is None else (a[0] if len(a) == 1 else a).copy()

        return {
            **asdict(self.cfg),
            "contextual": contextual,
            "edge_reward_estimate": stats(self.reward),
            "edge_visit_count": stats(self.count),
            "source_visit_count": stats(self.source),
            "edge_policy_weight": stats(self.weight),
            "potential": stats(self.potential()),
            "uncertainty": stats(self.uncertainty()),
            "last_policy_mix": last(self.last_mix),
            "last_policy_reliability": last(self.last_reliability),
        }


@dataclass(frozen=True)
class MemoryLaw:
    mode: Literal["traffic", "reward_gated", "adaptive_eta"]
    channel: Channel
    rho: float
    eta: float
    eta_max: float
    surprise_gain: float
    opportunity_gain: float
    reward_track_rate: float


class FlowDiagnostic(FlowStats):
    edge_flux: Array


class Diagnostic(FlowDiagnostic):
    alignment: Array
    weight_matrix_raw: Array
    weight_matrix: Array
    transition_matrix: Array
    beta_tensor: Array
    sponsor_friction: Array
    node_bias: Array
    row_entropy: Array
    effective_rank: Array
    mixing_time: float
    temperature: float


class OpportunityDiagnostic(TypedDict):
    edge_regret: Array
    regret_mass: Array
    destination_regret: Array
    total_traffic: float
    total_regret: float
    mean_opportunity_cost: float
    stale_flow_share: float


class OpportunitySummary(TypedDict):
    destination_regret: Array
    mean_opportunity_cost: float
    stale_flow_share: float
    total_regret: float


class DynamicTopologyKernel:
    """Computes transition matrices for one or many agents and steps them."""

    def __init__(
        self,
        topology: Topology,
        alpha: float = 1.0,
        beta: object = None,
        feedback_fn: FeedbackFn | None = None,
        feedback_rate: float = 0.1,
        temperature: float = 1.0,
        temperature_fn: Callable[[int], float] | None = None,
        feedback_noise: float = 0.02,
        weight_floor: float = 0.1,
        floor_sharpness: float = 5.0,
        node_bias: object = None,
        sponsor_friction: object = None,
        sponsor_decay: float = 0.0,
        rng: Rng | None = None,
    ) -> None:
        N = topology.N
        self.topo = topology
        self.alpha = alpha
        self.feedback_rate = feedback_rate
        self.temperature = temperature
        self._temperature_fn = temperature_fn
        self._feedback_fn = feedback_fn
        self._feedback_noise = feedback_noise
        self._weight_floor = weight_floor
        self._floor_sharpness = floor_sharpness
        self._sponsor_decay = min(max(sponsor_decay, 0.0), 1.0)
        # None keeps the legacy global stream, so np.random.seed workflows still apply.
        self._rng: Rng = rng if rng is not None else np.random.mtrand._rand
        self._beta = _beta_matrix(beta, N)
        self._beta_baseline = self._beta.copy()
        self._node_bias = _checked("node_bias", np.zeros(N) if node_bias is None else node_bias, (N,)).copy()
        friction = np.zeros((N, N)) if sponsor_friction is None else sponsor_friction
        self._sponsor_friction = _checked("sponsor_friction", friction, (N, N)).copy()
        self._friction_baseline = self._sponsor_friction.copy()
        self._neg_inf_mask = np.where(topology.adjacency_mask, 0.0, -np.inf)
        self._latent_distance: dict[tuple[int, int], float] = {}
        self._learner: _EdgeLearner | None = None
        self._memory_law: MemoryLaw | None = None
        self._reward_expectation = np.zeros(N)
        self._last_eta_effective: Array | None = None
        self._last_opportunity: OpportunitySummary | None = None

    # --- transition matrices -------------------------------------------------

    def _soft_floor(self, W: Array) -> Array:
        """Softplus floor; breaks softmax shift-invariance on purpose (sponsorship saturates)."""
        f, k = self._weight_floor, self._floor_sharpness
        delta = k * (W - f)
        with np.errstate(over="ignore", invalid="ignore"):
            smooth = np.log1p(np.exp(delta)) / k
        return f + np.where((delta > 20.0) | ~np.isfinite(delta), W - f, smooth)

    def _base_weights(self, tel: Array) -> Array:
        alignment = tel @ self.topo.node_features.T + self._node_bias
        coupled = self._beta * alignment[:, np.newaxis, :]
        return self.alpha * self.topo.distance_matrix - coupled - self._sponsor_friction

    def _temperature(self, step: int | None) -> float:
        if self._temperature_fn is not None and step is not None:
            return max(self._temperature_fn(step), 1e-8)
        return max(self.temperature, 1e-8)

    def _lane(self, tel: Array, step: int | None) -> tuple[Array, Array, float]:
        """Pre-arbitration softmax lane for a (K,F) batch: (P, W before floor, tau)."""
        W = self._base_weights(tel)
        learner = self._learner
        if learner is not None and learner.cfg.policy == "additive":
            W = W - learner.potential()[learner.contexts(tel)]
        tau = self._temperature(step)
        return masked_softmax(-self._soft_floor(W), self._neg_inf_mask, tau), W, tau

    def transition_matrix_batch(self, telemetry_batch: Array, step: int | None = None) -> Array:
        """(K,F) telemetry -> (K,N,N) row-stochastic matrices (rows of sinks are 0)."""
        tel = np.asarray(telemetry_batch, dtype=np.float64)
        P, _, _ = self._lane(tel, step)
        learner = self._learner
        if learner is None or learner.cfg.policy == "additive":
            return P
        return learner.arbitrate(P, tel)

    def transition_matrix(self, telemetry: Array, step: int | None = None) -> Array:
        P: Array = self.transition_matrix_batch(np.asarray(telemetry, dtype=np.float64)[np.newaxis, :], step)[0]
        return P

    # --- stepping ---------------------------------------------------------------

    def feedback(self, telemetry: Array, features: Array) -> Array:
        """Telemetry update for a (K,F) batch after visiting nodes with (K,F) features."""
        if self._feedback_fn is not None:
            fn = self._feedback_fn
            return np.stack([fn(t, f) for t, f in zip(telemetry, features, strict=True)])
        lam = self.feedback_rate
        new = (1.0 - lam) * telemetry + lam * features
        if self._feedback_noise > 0:
            new = new + self._rng.standard_normal(new.shape) * self._feedback_noise
        norms = np.linalg.norm(new, axis=1, keepdims=True)
        return new / np.where(norms > 0, norms, 1.0)

    def tick_decay(self) -> None:
        """Erode sponsorship above the at-init baselines by one time-step."""
        if self._sponsor_decay > 0:
            keep = 1.0 - self._sponsor_decay
            self._beta = _relax(self._beta, self._beta_baseline, keep, 0.0)
            self._sponsor_friction = _relax(self._sponsor_friction, self._friction_baseline, keep, 0.0)

    def step(self, agent: AgentState, decay: bool = True) -> tuple[int, Array]:
        """Move one agent; with several agents per tick pass decay=False and call tick_decay()."""
        P = self.transition_matrix(agent.telemetry, step=agent.step_count)
        row = P[agent.position]
        if np.sum(row) == 0:
            return agent.position, P
        nxt = int(self._rng.choice(self.topo.N, p=row))
        agent.telemetry = self.feedback(agent.telemetry[np.newaxis, :], self.topo.node_features[[nxt]])[0]
        agent.position = nxt
        agent.history.append(nxt)
        agent.step_count += 1
        if decay:
            self.tick_decay()
        return nxt, P

    def simulate_batch(self, telemetry_batch: Array, start_indices: NDArray[np.intp], steps: int) -> NDArray[np.intp]:
        """Simulate K agents for `steps` ticks; returns (K, steps+1) paths."""
        K = telemetry_batch.shape[0]
        positions = start_indices.copy()
        tel = telemetry_batch.copy()
        paths = np.zeros((K, steps + 1), dtype=int)
        paths[:, 0] = positions
        for s in range(steps):
            rows = self.transition_matrix_batch(tel, step=s)[np.arange(K), positions, :]
            nxt = sample_rows(rows, self._rng.random((K, 1)))
            positions = np.where(rows.sum(axis=1) == 0, positions, nxt)
            tel = self.feedback(tel, self.topo.node_features[positions])
            paths[:, s + 1] = positions
            self.tick_decay()
        return paths

    # --- interventions ------------------------------------------------------------

    def set_edge_active(self, from_idx: int, to_idx: int, active: bool, distance: float | None = None) -> None:
        """Activate (needs a finite positive distance, or a remembered one) or prune an edge."""
        if from_idx == to_idx:
            raise ValueError("cannot toggle a self-loop")
        edge, D = (from_idx, to_idx), self.topo.distance_matrix
        if not active:
            if np.isfinite(D[edge]):
                self._latent_distance[edge] = float(D[edge])
            D[edge] = np.inf
        else:
            d = distance if distance is not None else self._latent_distance.get(edge)
            if d is None or not 0.0 < float(d) < np.inf:
                raise ValueError("activating an edge needs a finite positive distance")
            D[edge] = float(d)
        self.topo.adjacency_mask[edge] = active
        self._neg_inf_mask[edge] = 0.0 if active else -np.inf

    def sponsor_edge(self, from_idx: int, to_idx: int, boost: float) -> None:
        self._beta[from_idx, to_idx] += boost

    def sponsor_node(self, node_idx: int, boost: float) -> None:
        self._beta[:, node_idx] += boost

    # --- edge learning --------------------------------------------------------------

    def configure_edge_learning(
        self,
        mode: EdgeMode = "static",
        reward_gain: float = 1.0,
        uncertainty_gain: float = 1.0,
        ucb_c: float = 1.0,
        initial_reward: float = 0.0,
        context_centroids: Array | None = None,
        policy: Literal["additive", "arbitrated"] = "additive",
        policy_mix_min: float = 0.0,
        policy_mix_max: float = 0.35,
        policy_uncertainty_scale: float = 0.10,
        policy_temperature: float = 0.25,
        policy_reliability: Literal["none", "centroid_margin"] = "none",
        policy_reliability_floor: float = 0.0,
        policy_reliability_scale: float = 0.10,
        exp3_gamma: float = 0.10,
        exp3_eta: float = 0.20,
        exp3_ix: float | None = None,
    ) -> None:
        """static (default, off) | ucb (reward + optimism) | exp3 (EXP3-IX, arbitrated only)."""
        _require_choice("mode", mode, ("static", "ucb", "exp3"))
        if mode == "static":
            self._learner = None
            return
        cfg = EdgeLearning(
            mode=mode, policy=policy, reward_gain=reward_gain, uncertainty_gain=uncertainty_gain,
            ucb_c=ucb_c, initial_reward=initial_reward,
            context_centroids=None if context_centroids is None else _unit_rows(context_centroids, self.topo.F),
            policy_mix_min=policy_mix_min, policy_mix_max=policy_mix_max,
            policy_uncertainty_scale=policy_uncertainty_scale, policy_temperature=policy_temperature,
            policy_reliability=policy_reliability, policy_reliability_floor=policy_reliability_floor,
            policy_reliability_scale=policy_reliability_scale, exp3_gamma=exp3_gamma, exp3_eta=exp3_eta,
            exp3_ix=exp3_eta / 2.0 if exp3_ix is None else exp3_ix,
        )
        _validate_edge_learning(cfg)
        centroids = cfg.context_centroids
        C, N, mask = (1 if centroids is None else len(centroids)), self.topo.N, self.topo.adjacency_mask
        self._learner = _EdgeLearner(
            cfg, mask, self._neg_inf_mask,
            reward=np.broadcast_to(np.where(mask, cfg.initial_reward, 0.0), (C, N, N)).copy(),
            count=np.zeros((C, N, N)),
            source=np.zeros((C, N)),
            weight=np.broadcast_to(mask.astype(np.float64), (C, N, N)).copy(),
        )

    def edge_learning_step(
        self,
        traffic: Array,
        node_reward: Array | None = None,
        edge_reward: Array | None = None,
        context_index: int | None = None,
    ) -> dict[str, object]:
        """Update edge statistics from realized traffic and one of node_reward (N,) / edge_reward (N,N)."""
        learner = self._learner
        if learner is None:
            return {"mode": "static", "traffic_mass": 0.0}
        N, mask = self.topo.N, self.topo.adjacency_mask
        traffic = np.where(mask, _checked("traffic", traffic, (N, N), non_negative=True), 0.0)
        c = learner.slot(context_index)
        if (node_reward is None) == (edge_reward is None):
            raise ValueError("provide exactly one of node_reward or edge_reward")
        if node_reward is not None:
            realized = np.broadcast_to(_checked("node_reward", node_reward, (N,)), (N, N))
        else:
            realized = _checked("edge_reward", edge_reward, (N, N))
        learner.update(c, traffic, np.where(mask, realized, 0.0))
        return {
            "mode": learner.cfg.mode,
            "context_index": context_index,
            "traffic_mass": float(traffic.sum()),
            "mean_reward_estimate": float(np.mean(learner.reward[c][mask])) if mask.any() else 0.0,
            "max_ucb_bonus": float(np.max(learner.potential()[c])),
        }

    def edge_learning_state(self) -> dict[str, object]:
        return {"mode": "static"} if self._learner is None else self._learner.state()

    # --- preference-memory law ---------------------------------------------------------

    def configure_memory_law(
        self,
        mode: MemoryMode = "static",
        channel: Channel = "friction",
        rho: float = 0.0,
        eta: float = 0.0,
        eta_max: float = 0.5,
        surprise_gain: float = 2.0,
        opportunity_gain: float = 0.0,
        reward_track_rate: float = 0.25,
        initial_expectation: float = 1.0,
    ) -> None:
        """traffic: d' = (1-eta)d + rho*T; reward_gated: deposit scaled by node reward;
        adaptive_eta: reward_gated with evaporation raised by surprise and opportunity cost.
        Acts on the delta above the at-init baseline of the chosen channel (S or beta)."""
        _require_choice("mode", mode, ("static", "traffic", "reward_gated", "adaptive_eta"))
        _require_choice("channel", channel, ("friction", "beta"))
        self._last_eta_effective = None
        self._last_opportunity = None
        if mode == "static":
            self._memory_law = None
            return
        self._memory_law = MemoryLaw(
            mode, channel, float(rho), float(eta), float(eta_max),
            float(surprise_gain), float(opportunity_gain), float(reward_track_rate),
        )
        self._reward_expectation = np.full(self.topo.N, float(initial_expectation))

    def opportunity_cost_diagnostic(self, traffic: Array, node_reward: Array) -> OpportunityDiagnostic:
        """Local regret of realized traffic versus the best reward reachable from each source."""
        N, mask = self.topo.N, self.topo.adjacency_mask
        traffic = np.where(mask, _checked("traffic", traffic, (N, N), non_negative=True), 0.0)
        reward = _checked("node_reward", node_reward, (N,))
        best = np.max(np.where(mask, reward[np.newaxis, :], -np.inf), axis=1)
        best = np.where(np.isfinite(best), best, reward)
        regret = np.where(mask, np.maximum(0.0, best[:, np.newaxis] - reward[np.newaxis, :]), 0.0)
        regret_mass = traffic * regret
        total, total_regret = float(traffic.sum()), float(regret_mass.sum())
        share = 1.0 / total if total > 0 else 0.0
        return {
            "edge_regret": regret,
            "regret_mass": regret_mass,
            "destination_regret": regret_mass.sum(axis=0) * share,
            "total_traffic": total,
            "total_regret": total_regret,
            "mean_opportunity_cost": total_regret * share,
            "stale_flow_share": float(traffic[regret > 0].sum()) * share,
        }

    def _adaptive_eta(self, law: MemoryLaw, traffic: Array, reward: Array) -> Array:
        visits = traffic.sum(axis=0)
        weight = visits / visits.sum() if visits.sum() > 0 else np.zeros_like(visits)
        surprise = np.maximum(0.0, self._reward_expectation - reward)
        eta = np.clip(law.eta + law.surprise_gain * weight * surprise, law.eta, law.eta_max)
        if law.opportunity_gain > 0.0:
            opp = self.opportunity_cost_diagnostic(traffic, reward)
            eta = np.clip(eta + law.opportunity_gain * opp["destination_regret"], law.eta, law.eta_max)
            self._last_opportunity = {
                "destination_regret": opp["destination_regret"],
                "mean_opportunity_cost": opp["mean_opportunity_cost"],
                "stale_flow_share": opp["stale_flow_share"],
                "total_regret": opp["total_regret"],
            }
        self._reward_expectation += law.reward_track_rate * weight * (reward - self._reward_expectation)
        return eta

    def memory_law_step(self, traffic: Array, node_reward: Array | None = None) -> dict[str, object]:
        """Apply one step of the configured memory law to traffic (N,N)."""
        law = self._memory_law
        if law is None:
            return {"mode": "static", "traffic_mass": 0.0, "deposit_mass": 0.0}
        N = self.topo.N
        traffic = np.where(self.topo.adjacency_mask, _checked("traffic", traffic, (N, N), non_negative=True), 0.0)
        self._last_opportunity = None
        eta, deposit = np.full(N, law.eta), law.rho * traffic
        if law.mode != "traffic":
            if node_reward is None:
                raise ValueError(f"mode {law.mode!r} requires node_reward")
            reward = _checked("node_reward", node_reward, (N,))
            deposit = deposit * reward[np.newaxis, :]
            if law.mode == "adaptive_eta":
                eta = self._adaptive_eta(law, traffic, reward)
        self._last_eta_effective = eta
        keep = 1.0 - eta[np.newaxis, :]
        if law.channel == "friction":
            self._sponsor_friction = _relax(self._sponsor_friction, self._friction_baseline, keep, deposit)
        else:
            self._beta = _relax(self._beta, self._beta_baseline, keep, deposit)
        opp = self._last_opportunity
        return {
            "mode": law.mode,
            "channel": law.channel,
            "traffic_mass": float(traffic.sum()),
            "deposit_mass": float(deposit.sum()),
            "mean_eta_effective": float(np.mean(eta)),
            "max_eta_effective": float(np.max(eta)),
            "opportunity_cost": None if opp is None else {
                k: float(opp[k]) for k in ("mean_opportunity_cost", "stale_flow_share", "total_regret")
            },
        }

    def memory_law_state(self) -> dict[str, object]:
        law = self._memory_law
        if law is None:
            return {"mode": "static"}
        return {
            **asdict(law),
            "reward_expectation": self._reward_expectation.copy(),
            "last_eta_effective": None if self._last_eta_effective is None else self._last_eta_effective.copy(),
            "last_opportunity_diagnostic": self._last_opportunity,
        }

    # --- diagnostics -------------------------------------------------------------------

    def row_entropy(self, row: Array) -> float:
        return float(entropy_bits(row))

    def transition_entropy(self, telemetry: Array) -> Array:
        return entropy_bits(self.transition_matrix(telemetry))

    def effective_rank(self, telemetry: Array) -> Array:
        return np.power(2.0, self.transition_entropy(telemetry))

    def _chain(self, telemetry: Array) -> Array:
        """Frozen-telemetry chain with dangling rows made absorbing."""
        return _absorb_dangling(self.transition_matrix(np.asarray(telemetry, dtype=np.float64)).copy())

    def mixing_time_estimate(
        self, telemetry: Array, method: Literal["tv", "spectral"] = "tv", threshold: float = 0.25, horizon: int = 2000
    ) -> float:
        """tv: first t with worst-start TV(P^t, pi) <= threshold (inf if not reached);
        spectral: legacy 1/(1-|lambda_2|), rigorous only for reversible chains."""
        _require_choice("method", method, ("tv", "spectral"))
        P = self._chain(telemetry)
        if method == "spectral":
            return spectral_mixing_time(P)
        pi = self.stationary_distribution(telemetry)
        M = P.copy()
        for t in range(1, int(horizon) + 1):
            if 0.5 * np.max(np.abs(M - pi[np.newaxis, :]).sum(axis=1)) <= threshold:
                return float(t)
            M = M @ P
        return float("inf")

    def stationary_distribution(self, telemetry: Array, max_iter: int = 10000, tol: float = 1e-12) -> Array:
        """Power iteration; dangling rows are treated as absorbing."""
        P = self._chain(telemetry)
        pi = np.full(self.topo.N, 1.0 / self.topo.N)
        for _ in range(max_iter):
            nxt = pi @ P
            nxt = nxt / nxt.sum() if nxt.sum() > 0 else nxt
            if np.linalg.norm(nxt - pi, ord=1) < tol:
                return nxt
            pi = nxt
        return pi

    def stationary_distribution_direct(self, telemetry: Array, tol: float = 1e-10) -> Array:
        """Solve pi P = pi, sum(pi) = 1; falls back to power iteration if the solve is invalid."""
        P, n = self._chain(telemetry), self.topo.N
        A = P.T - np.eye(n)
        A[-1, :] = 1.0
        try:
            pi = np.linalg.solve(A, np.eye(n)[-1])
        except np.linalg.LinAlgError:
            return self.stationary_distribution(telemetry)
        valid = (
            np.all(np.isfinite(pi))
            and not np.any(pi < -tol)
            and abs(float(pi.sum()) - 1.0) <= tol
            and np.linalg.norm(pi @ P - pi, ord=1) <= max(10.0 * tol, 1e-9)
        )
        pi = np.clip(pi, 0.0, None)
        if not valid or pi.sum() <= 0:
            return self.stationary_distribution(telemetry)
        normalized: Array = pi / pi.sum()
        return normalized

    def _gated_lane(self, telemetry: Array, step: int | None) -> tuple[Array, Array]:
        """Lane P and the scaled sensitivity sigma(k(W - floor)) * P / tau, both (N,N)."""
        P, W, tau = self._lane(np.asarray(telemetry, dtype=np.float64)[np.newaxis, :], step)
        with np.errstate(over="ignore"):
            gate = 1.0 / (1.0 + np.exp(-self._floor_sharpness * (W[0] - self._weight_floor)))
        return P[0], gate * P[0] / tau

    def edge_leverage(self, telemetry: Array, step: int | None = None) -> Array:
        """dP_ij/dS_ij = sigma(k(W_ij - floor)) P_ij (1 - P_ij) / tau at frozen telemetry."""
        P, sensitivity = self._gated_lane(telemetry, step)
        return np.where(self.topo.adjacency_mask, sensitivity * (1.0 - P), 0.0)

    def stationary_leverage(self, telemetry: Array, step: int | None = None) -> Array:
        """G[i,j,:] = d pi / d S_ij via Schweitzer's formula with Z = (I - P + 1 pi^T)^-1."""
        P, sensitivity = self._gated_lane(telemetry, step)
        chain = _absorb_dangling(P.copy())
        pi, n = self.stationary_distribution(telemetry), self.topo.N
        Z = np.linalg.inv(np.eye(n) - chain + np.outer(np.ones(n), pi))
        coef = np.where(self.topo.adjacency_mask, pi[:, np.newaxis] * sensitivity, 0.0)
        G = coef[:, :, np.newaxis] * (Z[np.newaxis, :, :] - (chain @ Z)[:, np.newaxis, :])
        return np.where(self.topo.adjacency_mask[:, :, np.newaxis], G, 0.0)

    def flow_diagnostic(self, telemetry: Array) -> FlowDiagnostic:
        """Stationary edge flux pi_i P_ij with its circulation and entropy production."""
        flux = self.stationary_distribution(telemetry)[:, np.newaxis] * self.transition_matrix(telemetry)
        return {"edge_flux": flux, **flow_stats(flux)}

    def get_diagnostic(self, telemetry: Array) -> Diagnostic:
        tel = np.asarray(telemetry, dtype=np.float64)
        W_raw = self._base_weights(tel[np.newaxis, :])[0]
        return {
            "alignment": self.topo.node_features @ tel + self._node_bias,
            "weight_matrix_raw": W_raw,
            "weight_matrix": self._soft_floor(W_raw),
            "transition_matrix": self.transition_matrix(tel),
            "beta_tensor": self._beta.copy(),
            "sponsor_friction": self._sponsor_friction.copy(),
            "node_bias": self._node_bias.copy(),
            "row_entropy": self.transition_entropy(tel),
            "effective_rank": self.effective_rank(tel),
            "mixing_time": self.mixing_time_estimate(tel),
            "temperature": self.temperature,
            **self.flow_diagnostic(tel),
        }


def _beta_matrix(beta: object, N: int) -> Array:
    b = np.asarray(2.0 if beta is None else beta, dtype=np.float64)
    if b.ndim == 0 or b.shape in ((N,), (N, N)):
        return np.broadcast_to(b, (N, N)).copy()
    raise ValueError(f"beta must be scalar, (N,), or (N,N). Got shape {b.shape}")


_NON_NEGATIVE = (
    "reward_gain", "uncertainty_gain", "ucb_c", "policy_mix_min", "policy_mix_max",
    "policy_uncertainty_scale", "policy_temperature", "policy_reliability_floor",
    "policy_reliability_scale", "exp3_gamma", "exp3_eta", "exp3_ix",
)


def _validate_edge_learning(cfg: EdgeLearning) -> None:
    _require_choice("policy", cfg.policy, ("additive", "arbitrated"))
    _require_choice("policy_reliability", cfg.policy_reliability, ("none", "centroid_margin"))
    if cfg.mode == "exp3" and cfg.policy != "arbitrated":
        raise ValueError("exp3 edge learning requires policy='arbitrated'")
    for name in _NON_NEGATIVE:
        value = float(getattr(cfg, name))
        if not (np.isfinite(value) and value >= 0):
            raise ValueError(f"{name} must be finite and non-negative")
    for message, ok in (
        ("policy_mix_min must be <= policy_mix_max", cfg.policy_mix_min <= cfg.policy_mix_max),
        ("policy_reliability_floor must be <= 1", cfg.policy_reliability_floor <= 1.0),
        ("exp3_gamma must be <= 1", cfg.exp3_gamma <= 1.0),
        ("initial_reward must be finite", bool(np.isfinite(cfg.initial_reward))),
    ):
        if not ok:
            raise ValueError(message)


def _unit_rows(centroids: Array, F: int) -> Array:
    c = np.asarray(centroids, dtype=np.float64)
    if c.ndim != 2 or c.shape[1] != F or len(c) == 0 or not np.all(np.isfinite(c)):
        raise ValueError(f"context_centroids must be a finite, non-empty (K,{F}) array. Got {c.shape}")
    return c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12)


def topology_from_edges(
    nodes: dict[str, Array], edges: list[tuple[str, str, float]], undirected: bool = True
) -> Topology:
    """Build a Topology from label -> features and (a, b, distance) edges."""
    labels = list(nodes)
    idx = {label: i for i, label in enumerate(labels)}
    D = np.full((len(labels), len(labels)), np.inf)
    np.fill_diagonal(D, 0.0)
    for a, b, dist in edges:
        D[idx[a], idx[b]] = dist
        if undirected:
            D[idx[b], idx[a]] = dist
    features = np.array([np.asarray(v, dtype=np.float64) for v in nodes.values()])
    return Topology(node_features=features, distance_matrix=D, labels=labels)


DynamicCirculator = DynamicTopologyKernel
