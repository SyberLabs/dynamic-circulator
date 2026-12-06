import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { ReactElement } from 'react';
import ForceGraph2D from 'react-force-graph-2d';
import type { ForceGraphMethods, LinkObject, NodeObject } from 'react-force-graph-2d';
import {
  BarList, Brand, ControlSection, GroupMixer, Inspector, Loading, SliderField, SponsorPicker, StatsBar, StatusBanner,
} from '../components/UIControls';
import {
  fetchJson, graphEdges, groupsFromPresets, interventionMatrices, position, sendJson, sponsorTarget, streamUrl, transitBetween,
} from '../lib';
import type { Group, SimFrame, SponsorMode, Topology } from '../lib';

const GROUP_COLORS = ['#f5a623', '#34d399', '#4f8ef5', '#9b6cf7'];
const SPONSOR_NOTES = {
  none: 'Standard topology routing.',
  beta: 'Alignment-coupled amplification.',
  friction: 'Alignment-independent cost reduction.',
};

interface Controls {
  agents: number;
  temperature: number;
  sponsor: SponsorMode;
  decay: number;
  groups: Group[];
}
type SetControls = (patch: Partial<Controls>) => void;

interface MallNode {
  id: number;
  name: string;
  color: string;
}
type GraphNode = NodeObject<MallNode>;
type GraphLink = LinkObject<MallNode, object>;

const sum = (values: number[]): number => values.reduce((a, b) => a + b, 0);
const countOf = (sim: SimFrame | null, id: number): number => sim?.node_counts[id] ?? 0;

function drawText(ctx: CanvasRenderingContext2D, text: string, [x, y]: [number, number]): void {
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, x, y);
}

function NodeInspector({ id, topology, sim, onClose }: { id: number; topology: Topology; sim: SimFrame; onClose: () => void }): ReactElement {
  const occupancy = countOf(sim, id);
  const outRow = sim.edge_counts[id] ?? [];
  const top = topology.labels
    .map((label, j) => ({ label: `→ ${label}`, transit: outRow[j] ?? 0 }))
    .filter(x => x.transit > 0)
    .sort((a, b) => b.transit - a.transit)
    .slice(0, 6);
  const peak = top[0]?.transit ?? 1;
  return (
    <Inspector
      title={topology.labels[id] ?? ''}
      onClose={onClose}
      heading="Transits by edge"
      bars={top.map(x => ({ label: x.label, value: String(x.transit), fraction: x.transit / peak }))}
      rows={[
        ['Agents here', String(occupancy), 'var(--green)'],
        ['Share of population', `${((occupancy / (sum(sim.node_counts) || 1)) * 100).toFixed(1)}%`, 'var(--blue)'],
        ['Inflow (transits)', String(sum(sim.edge_counts.map(row => row[id] ?? 0))), 'var(--purple)'],
        ['Outflow (transits)', String(sum(outRow)), 'var(--amber)'],
      ]}
    />
  );
}

function DecayControl({ decay, set }: { decay: number; set: SetControls }): ReactElement {
  return (
    <div style={{ marginTop: 14 }}>
      <SliderField label="Intervention decay" range={[0, 0.05, 0.001]} value={decay} tone="amber"
        valueLabel={decay === 0 ? 'Off' : `${(decay * 100).toFixed(1)}% / step`}
        ends={['Persistent', 'Fast decay']} onChange={value => { set({ decay: value }); }} />
      {decay > 0 && (
        <div style={{ fontSize: 10, color: 'var(--text-muted)', marginTop: 6, fontStyle: 'italic', lineHeight: 1.5 }}>
          Half-life about {Math.round(Math.log(2) / decay)} steps
        </div>
      )}
    </div>
  );
}

function Occupancy({ labels, sim }: { labels: string[]; sim: SimFrame }): ReactElement {
  const maxCount = Math.max(...sim.node_counts, 1);
  return (
    <ControlSection title="Node Occupancy">
      <BarList color="var(--green)" bars={labels.map((label, i) => ({
        label, value: String(countOf(sim, i)), fraction: countOf(sim, i) / maxCount,
      }))} />
    </ControlSection>
  );
}

function MallSidebar({ topology, sim, wsError, controls, set }: {
  topology: Topology; sim: SimFrame | null; wsError: boolean; controls: Controls; set: SetControls;
}): ReactElement {
  const { agents, temperature, sponsor, decay, groups } = controls;
  return (
    <aside className="sidebar">
      <Brand title="Agent Flow Simulator" subtitle="Discrete Agent Mechanics" />
      {wsError && <StatusBanner tone="red">Stream disconnected. Reload to reconnect.</StatusBanner>}
      <StatsBar stats={[
        ['Stationary', sim ? String(sim.active_stationary) : '--', 'green'],
        ['In Transit', sim ? String(sim.active_transit) : '--', 'amber'],
      ]} />
      <div className="sidebar-content">
        <ControlSection title="Total Agents">
          <SliderField label="Active population" range={[10, 5000, 10]} value={agents} tone="green"
            valueLabel={`${agents.toLocaleString()} agents`} ends={['Min', 'Max']}
            onChange={value => { set({ agents: Math.round(value) }); }} />
        </ControlSection>
        {groups.length > 0 && (
          <ControlSection title="Agent Mix" description="Drag to adjust the intent profile. Values auto-normalize to 100%.">
            <GroupMixer groups={groups} onChange={next => { set({ groups: next }); }} />
          </ControlSection>
        )}
        <ControlSection title="Exploration Tau">
          <SliderField label="Route softness" range={[0.01, 5, 0.01]} value={temperature}
            valueLabel={`tau ${temperature.toFixed(2)}`} ends={['Greedy', 'Explore']}
            onChange={value => { set({ temperature: value }); }} />
        </ControlSection>
        <ControlSection title="Intervention Mode">
          <SponsorPicker value={sponsor} onChange={mode => { set({ sponsor: mode }); }} notes={SPONSOR_NOTES} />
          {sponsor !== 'none' && <DecayControl decay={decay} set={set} />}
        </ControlSection>
        {sim && <Occupancy labels={topology.labels} sim={sim} />}
      </div>
    </aside>
  );
}

function MallGraph({ topology, sim, onSelect }: {
  topology: Topology; sim: SimFrame | null; onSelect: (id: number | null) => void;
}): ReactElement {
  const fgRef = useRef<ForceGraphMethods<GraphNode, GraphLink> | undefined>(undefined);
  const graphData = useMemo(() => {
    const colors = new Map([[sponsorTarget(topology.labels), '#9b6cf7'], [0, topology.accent]]);
    return {
      nodes: topology.labels.map((name, id) => ({ id, name, color: colors.get(id) ?? '#4f8ef5', val: id === 0 ? 3 : 2 })),
      links: graphEdges(topology),
    };
  }, [topology]);

  const paintNode = useCallback((node: GraphNode, ctx: CanvasRenderingContext2D, scale: number) => {
    const count = countOf(sim, node.id);
    const [x, y] = position(node);
    ctx.font = `600 ${String(12 / scale)}px Inter`;
    ctx.fillStyle = 'white';
    drawText(ctx, node.name, [x, y - 12 / scale]);
    ctx.fillStyle = count > 0 ? '#34d399' : '#7a82a0';
    drawText(ctx, String(count), [x, y + 6 / scale]);
  }, [sim]);

  const paintLink = useCallback((link: GraphLink, ctx: CanvasRenderingContext2D, scale: number) => {
    const { source: s, target: t } = link;
    if (typeof s !== 'object' || typeof t !== 'object') return;
    const transit = transitBetween(sim?.edge_counts, s.id, t.id);
    if (transit === 0) return;
    const [[sx, sy], [tx, ty]] = [position(s), position(t)];
    const [x, y] = [(sx + tx) / 2, (sy + ty) / 2];
    ctx.font = `600 ${String(10 / scale)}px JetBrains Mono`;
    ctx.fillStyle = 'rgba(0,0,0,0.65)';
    ctx.fillRect(x - 16 / scale, y - 7 / scale, 32 / scale, 14 / scale);
    ctx.fillStyle = '#f5a623';
    drawText(ctx, String(transit), [x, y]);
  }, [sim]);

  return (
    <ForceGraph2D<MallNode, object>
      ref={fgRef}
      graphData={graphData}
      nodeRelSize={5}
      nodeColor="color"
      linkColor={() => 'rgba(255,255,255,0.08)'}
      linkWidth={2}
      linkDirectionalArrowLength={topology.undirected ? 0 : 5}
      linkDirectionalArrowRelPos={0.85}
      linkDirectionalArrowColor={() => 'rgba(255,255,255,0.35)'}
      nodeCanvasObjectMode={() => 'after'}
      nodeCanvasObject={paintNode}
      linkCanvasObjectMode={() => 'after'}
      linkCanvasObject={paintLink}
      d3AlphaDecay={0.03}
      d3VelocityDecay={0.3}
      onEngineStop={() => { fgRef.current?.zoomToFit(500, 80); }}
      backgroundColor="transparent"
      onNodeClick={node => { onSelect(node.id); }}
      onBackgroundClick={() => { onSelect(null); }}
    />
  );
}

export default function MallPort(): ReactElement {
  const wsRef = useRef<WebSocket | undefined>(undefined);
  const [topology, setTopology] = useState<Topology | null>(null);
  const [sim, setSim] = useState<SimFrame | null>(null);
  const [wsError, setWsError] = useState(false);
  const [selected, setSelected] = useState<number | null>(null);
  const [controls, setControls] = useState<Controls>({ agents: 1000, temperature: 1.0, sponsor: 'none', decay: 0, groups: [] });
  const set = useCallback((patch: Partial<Controls>) => { setControls(prev => ({ ...prev, ...patch })); }, []);

  // Open the stream only after the topology arrives, so the first frame carries the preset mix.
  useEffect(() => {
    let cancelled = false;
    fetchJson<Topology>('/api/topology')
      .then(topo => {
        if (cancelled) return;
        const groups = groupsFromPresets(topo.intentPresets, GROUP_COLORS);
        setTopology(topo);
        set({ groups });
        const ws = new WebSocket(streamUrl());
        ws.onopen = () => { sendJson(ws, { K: 1000, temperature: 1.0, groups: groups.map(g => [g.pct, g.val]) }); };
        ws.onmessage = event => { setSim(JSON.parse(String(event.data)) as SimFrame); };
        ws.onerror = () => { setWsError(true); };
        wsRef.current = ws;
      })
      .catch(() => { setWsError(true); });
    return () => {
      cancelled = true;
      wsRef.current?.close();
    };
  }, [set]);

  useEffect(() => {
    if (!topology) return;
    const { agents, temperature, sponsor, decay, groups } = controls;
    const target = sponsorTarget(topology.labels);
    sendJson(wsRef.current, {
      K: agents,
      temperature,
      groups: groups.map(g => [g.pct, g.val]),
      ...interventionMatrices(topology.N, { mode: sponsor, source: Math.min(1, topology.N - 1), target }),
      sponsor_decay: decay,
    });
  }, [controls, topology]);

  if (!topology) {
    return <Loading message={wsError ? 'Backend unreachable. Is uvicorn running?' : 'Connecting to agent flow simulator...'} />;
  }
  return (
    <div className="app-shell">
      <MallSidebar topology={topology} sim={sim} wsError={wsError} controls={controls} set={set} />
      <main className="graph-area">
        <MallGraph topology={topology} sim={sim} onSelect={id => { setSelected(prev => (prev === id ? null : id)); }} />
        {selected !== null && sim && (
          <NodeInspector id={selected} topology={topology} sim={sim} onClose={() => { setSelected(null); }} />
        )}
      </main>
    </div>
  );
}
