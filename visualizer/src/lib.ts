export interface Topology {
  labels: string[];
  adjacencyMask: number[][];
  N: number;
  presetName: string;
  intentPresets: Record<string, number[]>;
  accent: string;
  undirected: boolean;
  nodeBias: number[];
}

export interface SimFrame {
  node_counts: number[];
  edge_counts: number[][];
  active_transit: number;
  active_stationary: number;
}

export interface Group {
  name: string;
  val: number[];
  pct: number;
  color: string;
}

export type SponsorMode = 'none' | 'beta' | 'friction';

export interface Edge {
  source: number;
  target: number;
}

/** The backend is the only producer of these payloads; its pytest suite pins their shape. */
export async function fetchJson<T>(url: string, body?: unknown): Promise<T> {
  const init: RequestInit | undefined = body === undefined
    ? undefined
    : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) };
  const res = await fetch(url, init);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return (await res.json()) as T;
}

export function streamUrl(sessionId?: string): string {
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  const query = sessionId === undefined ? '' : `?session_id=${sessionId}`;
  return `${protocol}//${window.location.host}/api/mall/stream${query}`;
}

export function groupsFromPresets(presets: Record<string, number[]>, colors: string[]): Group[] {
  const entries = Object.entries(presets);
  return entries.map(([name, val], i) => ({ name, val, pct: 1 / entries.length, color: colors[i % colors.length] ?? '#4f8ef5' }));
}

/** Set one group's share, then renormalize all shares to sum to 1. */
export function rebalance(groups: Group[], index: number, pct: number): Group[] {
  const next = groups.map((g, i) => (i === index ? { ...g, pct } : g));
  const sum = next.reduce((acc, g) => acc + g.pct, 0);
  return next.map(g => ({ ...g, pct: sum > 0 ? g.pct / sum : 1 / next.length }));
}

/** One link per connected pair on undirected graphs, one per arc on directed graphs. */
export function graphEdges(topology: Topology): Edge[] {
  const mask = topology.adjacencyMask;
  const has = (i: number, j: number): boolean => (mask[i]?.[j] ?? 0) > 0;
  const edges: Edge[] = [];
  topology.labels.forEach((_, i) => topology.labels.forEach((__, j) => {
    const keep = topology.undirected ? i < j && (has(i, j) || has(j, i)) : i !== j && has(i, j);
    if (keep) edges.push({ source: i, target: j });
  }));
  return edges;
}

/** Last node whose label names a destination-like place, else the last node. */
export function sponsorTarget(labels: string[]): number {
  const keywords = ['outlet', 'gate', 'retail', 'distribution', 'cbd', 'market', 'square'];
  const hits = labels.map((label, i) => (keywords.some(k => label.toLowerCase().includes(k)) ? i : -1));
  const last = Math.max(...hits);
  return last >= 0 ? last : labels.length - 1;
}

export interface Intervention {
  mode: SponsorMode;
  source: number;
  target: number;
}

export function interventionMatrices(n: number, { mode, source, target }: Intervention): { beta: number[][]; sponsor_friction: number[][] } {
  const matrix = (fill: number): number[][] => Array.from({ length: n }, () => Array<number>(n).fill(fill));
  const beta = matrix(5.0);
  const sponsor_friction = matrix(0.0);
  const row = { none: undefined, beta: beta[source], friction: sponsor_friction[source] }[mode];
  if (row) row[target] = mode === 'beta' ? 15.0 : 8.0;
  return { beta, sponsor_friction };
}

export function sendJson(ws: WebSocket | undefined, payload: unknown): void {
  if (ws?.readyState === WebSocket.OPEN) ws.send(JSON.stringify(payload));
}

/** Agents currently travelling between a and b in either direction. */
export function transitBetween(counts: number[][] | undefined, a: number, b: number): number {
  const at = (i: number, j: number): number => counts?.[i]?.[j] ?? 0;
  return at(a, b) + at(b, a);
}

export function position(node: { x?: number; y?: number }): [number, number] {
  return [node.x ?? 0, node.y ?? 0];
}
