import asyncio
import csv
import io
import traceback
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from adapters import ADAPTERS
from kernel import Array
from session import DEFAULT_SESSION_ID, SessionManager, SessionState, build_session, custom_adapter, neutral_simulator

SIM_TICK_HZ = 10
MAX_QUEUE_SIZE = 5

session_manager = SessionManager()
kernel = session_manager.get().kernel
sim = session_manager.get().sim
# websocket -> (session id, bounded frame queue); slow clients drop frames instead of stalling.
client_queues: dict[WebSocket, tuple[str, asyncio.Queue[dict[str, object]]]] = {}


async def tick_and_broadcast() -> None:
    loop = asyncio.get_running_loop()
    stats = {s.session_id: await loop.run_in_executor(None, s.sim.tick) for s in session_manager.all_active()}
    for session_id, queue in list(client_queues.values()):
        if session_id in stats and not queue.full():
            queue.put_nowait(stats[session_id])


async def simulation_loop() -> None:
    while True:
        try:
            await tick_and_broadcast()
        except Exception:
            traceback.print_exc()
        await asyncio.sleep(1.0 / SIM_TICK_HZ)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    task = asyncio.create_task(simulation_loop())
    yield
    task.cancel()


app = FastAPI(title="Dynamic Topology Kernel API", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def session_id_of(request: Request | WebSocket) -> str:
    return request.query_params.get("session_id") or request.cookies.get("session_id") or DEFAULT_SESSION_ID


def session_of(request: Request | WebSocket) -> SessionState:
    return session_manager.get(session_id_of(request))


def finite(a: Array) -> list[object]:
    """JSON-safe matrix: +-inf -> +-9999.9, nan -> 0."""
    values: list[object] = np.nan_to_num(a, nan=0.0, posinf=9999.9, neginf=-9999.9).tolist()
    return values


def topology_payload(state: SessionState) -> dict[str, object]:
    topo, adapter = state.kernel.topo, state.adapter
    return {
        "labels": topo.labels,
        "nodesConfig": topo.node_features.tolist(),
        "distanceMatrix": finite(topo.distance_matrix),
        "adjacencyMask": topo.adjacency_mask.astype(int).tolist(),
        "N": topo.N,
        "F": topo.F,
        "presetName": adapter.name,
        "featureLabels": adapter.feature_labels,
        "intentPresets": adapter.intent_presets,
        "icon": adapter.icon,
        "accent": adapter.accent,
        "undirected": adapter.undirected,
        "sessionId": state.session_id,
        "nodeBias": state.kernel._node_bias.tolist(),
    }


class DiagnosticRequest(BaseModel):
    telemetry: list[float]
    beta: list[list[float]]
    sponsor_friction: list[list[float]]
    node_bias: list[float]
    temperature: float


class TopologyLoadRequest(BaseModel):
    preset: str | None = None
    nodes: dict[str, list[float]] | None = None
    edges: list[tuple[str, str, float]] | None = None
    undirected: bool = True


@app.get("/api/topology")
def get_topology(request: Request) -> dict[str, object]:
    return topology_payload(session_of(request))


@app.get("/api/topology/presets")
def list_presets() -> dict[str, object]:
    return {key: adapter.to_api_meta() for key, adapter in ADAPTERS.items()}


@app.get("/api/topology/stationary")
def get_stationary_distribution(request: Request, telemetry: str | None = None) -> dict[str, object]:
    state = session_of(request)
    try:
        tel = state.sim.telemetries.mean(axis=0) if telemetry is None else np.array(telemetry.split(","), dtype=float)
    except ValueError as e:
        raise HTTPException(400, detail="telemetry must be comma-separated floats") from e
    if len(tel) != state.kernel.topo.F:
        raise HTTPException(400, detail=f"telemetry must have length {state.kernel.topo.F}")
    pi = state.kernel.stationary_distribution(tel)
    return {
        "sessionId": state.session_id, "labels": state.kernel.topo.labels,
        "stationary": pi.tolist(), "sum": float(pi.sum()),
    }


@app.get("/api/metrics/history")
def get_metrics_history(request: Request) -> dict[str, object]:
    state = session_of(request)
    return {"sessionId": state.session_id, "history": state.sim.get_metric_history()}


@app.post("/api/topology/load")
def load_topology(req: TopologyLoadRequest, request: Request) -> dict[str, object]:
    sid = session_id_of(request)
    if req.preset is not None:
        if req.preset not in ADAPTERS:
            raise HTTPException(404, detail=f"Unknown adapter '{req.preset}'. Available: {list(ADAPTERS)}")
        adapter = ADAPTERS[req.preset]
    elif req.nodes and req.edges is not None:
        adapter = custom_adapter(req.nodes, req.edges, req.undirected)
    else:
        raise HTTPException(400, detail="Provide 'preset' or 'nodes'+'edges'.")
    try:
        state = session_manager.put(build_session(adapter, sid))
    except Exception as e:
        raise HTTPException(400, detail=str(e)) from e
    return {**topology_payload(state), "status": "ok"}


@app.post("/api/diagnostic")
def post_diagnostic(req: DiagnosticRequest, request: Request) -> dict[str, object]:
    kern = session_of(request).kernel
    N, F = kern.topo.N, kern.topo.F
    shapes = {"telemetry": (req.telemetry, (F,)), "beta": (req.beta, (N, N)),
              "sponsor_friction": (req.sponsor_friction, (N, N)), "node_bias": (req.node_bias, (N,))}
    arrays = {}
    for name, (value, shape) in shapes.items():
        try:
            arr = np.array(value, dtype=np.float64)
        except ValueError:  # ragged rows
            arr = None
        if arr is None or arr.shape != shape:
            raise HTTPException(400, detail=f"{name} must have shape {shape}")
        arrays[name] = arr
    kern.temperature = max(req.temperature, 1e-8)
    kern._beta, kern._sponsor_friction = arrays["beta"], arrays["sponsor_friction"]
    kern._node_bias = arrays["node_bias"]
    diag = kern.get_diagnostic(arrays["telemetry"])
    return {
        "alignment": finite(diag["alignment"]),
        "weight_matrix_raw": finite(diag["weight_matrix_raw"]),
        "weight_matrix": finite(diag["weight_matrix"]),
        "transition_matrix": finite(diag["transition_matrix"]),
        "row_entropy": finite(diag["row_entropy"]),
        "effective_rank": finite(diag["effective_rank"]),
        "edge_flux": finite(diag["edge_flux"]),
        "edge_current": finite(diag["edge_current"]),
        "mixing_time": -1.0 if np.isinf(diag["mixing_time"]) else diag["mixing_time"],
        "entropy_production": diag["entropy_production"],
        "irreversible_flux": diag["irreversible_flux"],
    }


def report_csv(snapshot: dict[str, object], key: str) -> StreamingResponse:
    out = io.StringIO()
    writer = csv.writer(out)
    topology, simulation = snapshot["topology"], snapshot["simulation"]
    assert isinstance(topology, dict) and isinstance(simulation, dict)
    writer.writerows([
        ["# Dynamic Topology Kernel — Simulation Report"],
        ["# Topology", topology["labels"]],
        ["# Ticks", simulation["tick_count"]],
        ["# Agents (K)", simulation["K"]],
        [],
        ["NODE ANALYTICS"],
        ["Node", "Current Occupancy", "Total Visits", "Visit Rate / Tick", "Beta ROI", "Friction ROI"],
    ])
    node_rows, edge_rows = snapshot["node_analytics"], snapshot["edge_analytics"]
    assert isinstance(node_rows, list) and isinstance(edge_rows, list)
    node_keys = ("label", "current_occupancy", "total_visits", "visit_rate_per_tick", "beta_roi", "friction_roi")
    writer.writerows([[row[k] for k in node_keys] for row in node_rows])
    writer.writerows([[], ["EDGE ANALYTICS"], ["From", "To", "Total Crossings", "Flow / Tick"]])
    writer.writerows([[row[k] for k in ("from", "to", "total_crossings", "flow_per_tick")] for row in edge_rows])
    out.seek(0)
    disposition = f'attachment; filename="dtk_report_{key}.csv"'
    return StreamingResponse(out, media_type="text/csv", headers={"Content-Disposition": disposition})


@app.get("/api/export", response_model=None)
def export_report(
    request: Request, format: str = "json", reset: bool = False
) -> dict[str, object] | StreamingResponse:
    """Analytics report as JSON or CSV; reset=true clears cumulative counters after export."""
    state = session_of(request)
    snapshot = state.sim.get_report_snapshot()
    if reset:
        state.sim.reset_history()
    return report_csv(snapshot, state.adapter.key) if format == "csv" else snapshot


@app.post("/api/export/reset")
def reset_analytics(request: Request) -> dict[str, str]:
    session_of(request).sim.reset_history()
    return {"status": "ok", "message": "Analytics counters reset."}


def set_population(state: SessionState, value: object) -> None:
    if isinstance(value, list) and value:
        state.sim.set_population(value)


def set_agent_count(state: SessionState, value: object) -> None:
    k = int(str(value))
    if k != state.sim.K:
        state.sim = neutral_simulator(state.kernel, k, state.sim.time_multiplier)


def set_tensor(name: Literal["beta", "sponsor_friction"]) -> Callable[[SessionState, object], None]:
    def apply(state: SessionState, value: object) -> None:
        arr = np.array(value, dtype=np.float64)
        kern = state.kernel
        if name == "beta" and arr.shape == kern._beta.shape:
            kern._beta, kern._beta_baseline = arr, arr.copy()
        if name == "sponsor_friction" and arr.shape == kern._sponsor_friction.shape:
            kern._sponsor_friction, kern._friction_baseline = arr, arr.copy()

    return apply


def set_temperature(state: SessionState, value: object) -> None:
    state.kernel.temperature = max(float(str(value)), 1e-8)


def set_decay(state: SessionState, value: object) -> None:
    state.kernel._sponsor_decay = min(max(float(str(value)), 0.0), 1.0)


CONTROLS: dict[str, Callable[[SessionState, object], None]] = {
    "groups": set_population,
    "K": set_agent_count,
    "beta": set_tensor("beta"),
    "sponsor_friction": set_tensor("sponsor_friction"),
    "temperature": set_temperature,
    "sponsor_decay": set_decay,
}


@app.websocket("/api/mall/stream")
async def mall_stream(websocket: WebSocket) -> None:
    """Streams tick stats for the session; JSON messages from the client apply CONTROLS."""
    state = session_of(websocket)
    await websocket.accept()
    queue: asyncio.Queue[dict[str, object]] = asyncio.Queue(maxsize=MAX_QUEUE_SIZE)
    client_queues[websocket] = (state.session_id, queue)

    async def send_frames() -> None:
        while True:
            await websocket.send_json(await queue.get())

    sender = asyncio.create_task(send_frames())
    try:
        while True:
            apply_controls(state, await websocket.receive_json())
    except WebSocketDisconnect:
        pass
    finally:
        sender.cancel()
        client_queues.pop(websocket, None)


def apply_controls(state: SessionState, data: dict[str, object]) -> None:
    for key, apply in CONTROLS.items():
        try:
            if key in data:
                apply(state, data[key])
        except (TypeError, ValueError):
            traceback.print_exc()
