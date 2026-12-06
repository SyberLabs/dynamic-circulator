import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { ReactElement } from 'react';
import ForceGraph2D from 'react-force-graph-2d';
import type { ForceGraphMethods, LinkObject, NodeObject } from 'react-force-graph-2d';
import { GitCompareArrows } from 'lucide-react';
import { ControlSection, GroupMixer, Loading, SliderField, StatsBar } from '../components/UIControls';
import { fetchJson, graphEdges, groupsFromPresets, interventionMatrices, position, sendJson, streamUrl, transitBetween } from '../lib';
import type { Group, SimFrame, SponsorMode, Topology } from '../lib';

interface MetricHistory {
  mean_entropy: number[];
  mixing_time: number[];
}

interface City {
  topology: Topology | null;
  sim: SimFrame | null;
  history: MetricHistory | null;
  error: boolean;
}

type CityKey = 'wheel' | 'rhizome';
type CityNode = NodeObject<{ id: number; name: string; isTarget: boolean }>;
type CityLink = LinkObject<CityNode, object>;

const CITIES: Record<CityKey, { sessionId: string; preset: string; color: string; title: string; subtitle: string }> = {
  wheel: { sessionId: 'compare_wheel', preset: 'wheel_city', color: '#38bdf8', title: 'WHEEL City', subtitle: 'Radial hierarchy' },
  rhizome: { sessionId: 'compare_rhizome', preset: 'rhizome_city', color: '#34d399', title: 'RHIZOME City', subtitle: 'Distributed mesh' },
};
const CITY_KEYS: CityKey[] = ['wheel', 'rhizome'];
const GROUP_COLORS = ['#38bdf8', '#34d399', '#f5a623', '#9b6cf7', '#f87171'];
const MODE_TITLES: Record<SponsorMode, string> = { none: 'Baseline', beta: 'Preference Bias', friction: 'Friction Reduction' };
const EMPTY_CITY: City = { topology: null, sim: null, history: null, error: false };

/** First label matching the keywords in priority order, else the middle node. */
function compareTarget(labels: string[]): number {
  const keywords = ['cbd', 'market', 'square', 'station', 'cultural'];
  const hits = keywords.map(k => labels.findIndex(label => label.toLowerCase().includes(k))).filter(i => i >= 0);
  return hits[0] ?? Math.max(0, Math.floor(labels.length / 2));
}

const latest = (values: number[] | undefined): number | undefined => values?.[values.length - 1];
const fixed = (value: number | undefined, digits: number): string => value?.toFixed(digits) ?? '--';
const mixing = (value: number | undefined): string => (value !== undefined && value < 0 ? 'inf' : fixed(value, 1));

interface Controls {
  agents: number;
  temperature: number;
  sponsor: SponsorMode;
  groups: Group[];
}
type SetControls = (patch: Partial<Controls>) => void;

const metric = (city: City, key: keyof MetricHistory): number | undefined => latest(city.history?.[key]);
const counts = (city: City): number[] => city.sim?.node_counts ?? [];
const difference = (a: number | undefined, b: number | undefined): number | undefined =>
  a === undefined || b === undefined ? undefined : a - b;

function summarize(cities: Record<CityKey, City>): { stats: [string, string, 'green' | 'amber'][]; metrics: [string, string, string][] } {
  const wheelEntropy = metric(cities.wheel, 'mean_entropy');
  const rhizomeEntropy = metric(cities.rhizome, 'mean_entropy');
  const wheelHub = counts(cities.wheel)[0] ?? 0;
  const rhizomePeak = Math.max(...counts(cities.rhizome), 0);
  const delta = difference(rhizomeEntropy, wheelEntropy);
  return {
    stats: [['Entropy Delta', fixed(delta, 3), 'green'], ['Peak Load Gap', String(Math.max(0, wheelHub - rhizomePeak)), 'amber']],
    metrics: [
      ['WHEEL Entropy', fixed(wheelEntropy, 3), '#38bdf8'],
      ['RHIZOME Entropy', fixed(rhizomeEntropy, 3), '#34d399'],
      ['WHEEL Mixing', mixing(metric(cities.wheel, 'mixing_time')), '#38bdf8'],
      ['RHIZOME Mixing', mixing(metric(cities.rhizome, 'mixing_time')), '#34d399'],
      ['CBD Occupancy', String(wheelHub), '#f5a623'],
      ['Mesh Peak', String(rhizomePeak), '#9b6cf7'],
    ],
  };
}

function CompareControls({ controls, set }: { controls: Controls; set: SetControls }): ReactElement {
  const { agents, temperature, sponsor, groups } = controls;
  return (
    <div className="sidebar-content">
      <ControlSection title="Agent Count">
        <SliderField label="Shared population" range={[100, 3000, 100]} value={agents} tone="green"
          valueLabel={agents.toLocaleString()} ends={['100', '3,000']}
          onChange={value => { set({ agents: Math.round(value) }); }} />
      </ControlSection>
      <ControlSection title="Exploration Tau">
        <SliderField label="Route softness" range={[0.1, 4, 0.05]} value={temperature}
          valueLabel={`tau ${temperature.toFixed(2)}`} ends={['Greedy', 'Explore']}
          onChange={value => { set({ temperature: value }); }} />
      </ControlSection>
      <ControlSection title="Shared Agent Mix">
        <GroupMixer groups={groups} onChange={next => { set({ groups: next }); }} />
      </ControlSection>
      <ControlSection title="Synchronized Intervention">
        <div className="sponsor-cards">
          {(Object.keys(MODE_TITLES) as SponsorMode[]).map(mode => (
            <button type="button" key={mode} className={`compare-mode-button ${sponsor === mode ? `active-${mode}` : ''}`}
              onClick={() => { set({ sponsor: mode }); }} aria-pressed={sponsor === mode}>
              {MODE_TITLES[mode]}
            </button>
          ))}
        </div>
      </ControlSection>
    </div>
  );
}

function useCities(setGroups: (groups: Group[]) => void): { cities: Record<CityKey, City>; sockets: Partial<Record<CityKey, WebSocket>>; openSockets: number } {
  const [sockets] = useState<Partial<Record<CityKey, WebSocket>>>({});
  const [cities, setCities] = useState<Record<CityKey, City>>({ wheel: EMPTY_CITY, rhizome: EMPTY_CITY });
  const [openSockets, setOpenSockets] = useState(0);

  useEffect(() => {
    let cancelled = false;
    const patch = (key: CityKey, update: Partial<City>): void => {
      setCities(prev => ({ ...prev, [key]: { ...prev[key], ...update } }));
    };
    const boot = async (key: CityKey): Promise<void> => {
      const { sessionId, preset } = CITIES[key];
      const topology = await fetchJson<Topology>(`/api/topology/load?session_id=${sessionId}`, { preset });
      if (cancelled) return;
      patch(key, { topology, error: false });
      if (key === 'wheel') setGroups(groupsFromPresets(topology.intentPresets, GROUP_COLORS));
      const ws = new WebSocket(streamUrl(sessionId));
      sockets[key] = ws;
      ws.onopen = () => { setOpenSockets(n => n + 1); };
      ws.onmessage = event => { patch(key, { sim: JSON.parse(String(event.data)) as SimFrame }); };
      ws.onerror = () => { patch(key, { error: true }); };
    };
    CITY_KEYS.forEach(key => { boot(key).catch(() => { patch(key, { error: true }); }); });
    const poll = window.setInterval(() => {
      CITY_KEYS.forEach(key => {
        fetchJson<{ history: MetricHistory }>(`/api/metrics/history?session_id=${CITIES[key].sessionId}`)
          .then(data => { patch(key, { history: data.history }); })
          .catch(() => undefined);
      });
    }, 1200);
    return () => {
      cancelled = true;
      window.clearInterval(poll);
      Object.values(sockets).forEach(ws => { ws.close(); });
    };
  }, [sockets, setGroups]);

  return { cities, sockets, openSockets };
}

export default function ComparePort(): ReactElement {
  const [controls, setControls] = useState<Controls>({ agents: 1200, temperature: 1.0, sponsor: 'none', groups: [] });
  const set = useCallback((patch: Partial<Controls>) => { setControls(prev => ({ ...prev, ...patch })); }, []);
  const setGroups = useCallback((groups: Group[]) => { set({ groups }); }, [set]);
  const { cities, sockets, openSockets } = useCities(setGroups);
  const wheelTopology = cities.wheel.topology;
  const rhizomeTopology = cities.rhizome.topology;

  useEffect(() => {
    const { agents, temperature, sponsor, groups } = controls;
    if (groups.length === 0) return;
    const topologies = { wheel: wheelTopology, rhizome: rhizomeTopology };
    CITY_KEYS.forEach(key => {
      const topology = topologies[key];
      if (!topology) return;
      const target = compareTarget(topology.labels);
      sendJson(sockets[key], {
        K: agents,
        temperature,
        groups: groups.map(g => [g.pct, g.val]),
        ...interventionMatrices(topology.N, { mode: sponsor, source: target > 0 ? 0 : Math.min(1, topology.N - 1), target }),
        sponsor_decay: 0,
      });
    });
  }, [controls, openSockets, sockets, wheelTopology, rhizomeTopology]);

  if (!wheelTopology || !rhizomeTopology) {
    const failed = cities.wheel.error || cities.rhizome.error;
    return <Loading message={failed ? 'Comparison backend unavailable.' : 'Preparing city comparison...'} />;
  }
  const { stats, metrics } = summarize(cities);
  return (
    <div className="compare-shell">
      <aside className="compare-sidebar">
        <div className="sidebar-brand">
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <GitCompareArrows size={18} color="var(--green)" />
            <div>
              <h1>Topology Comparison</h1>
              <p>Same agents, different graph</p>
            </div>
          </div>
        </div>
        <StatsBar stats={stats} />
        <CompareControls controls={controls} set={set} />
      </aside>
      <main className="compare-main">
        <CityPanel cityKey="wheel" city={cities.wheel} topology={wheelTopology} />
        <CityPanel cityKey="rhizome" city={cities.rhizome} topology={rhizomeTopology} />
        <div className="compare-metric-strip">
          {metrics.map(([label, value, color]) => (
            <div key={label} className="compare-metric">
              <span>{label}</span>
              <strong style={{ color }}>{value}</strong>
            </div>
          ))}
        </div>
      </main>
    </div>
  );
}

function CityPanel({ cityKey, city, topology }: { cityKey: CityKey; city: City; topology: Topology }): ReactElement {
  const { color, title, subtitle } = CITIES[cityKey];
  const graphRef = useRef<ForceGraphMethods<CityNode, CityLink> | undefined>(undefined);
  // Live frames go through a ref so ticks never rebuild graphData and restart the layout.
  const simRef = useRef<SimFrame | null>(null);
  useEffect(() => {
    simRef.current = city.sim;
  });

  const graphData = useMemo(() => {
    const target = compareTarget(topology.labels);
    return {
      nodes: topology.labels.map((name, id) => ({ id, name, isTarget: id === target })),
      links: graphEdges(topology),
    };
  }, [topology]);

  const paintNode = useCallback((node: CityNode, ctx: CanvasRenderingContext2D, scale: number) => {
    const counts = simRef.current?.node_counts ?? [];
    const count = counts[node.id] ?? 0;
    const radius = 4 + (count / Math.max(...counts, 1)) * 7;
    const nodeColor = node.isTarget ? '#f5a623' : color;
    const [x, y] = position(node);
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, 2 * Math.PI);
    ctx.fillStyle = `${nodeColor}22`;
    ctx.fill();
    ctx.strokeStyle = nodeColor;
    ctx.lineWidth = 1.5 / scale;
    ctx.stroke();
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.font = `600 ${11 / scale}px Inter`;
    ctx.fillStyle = '#f0f2f8';
    ctx.fillText(node.name, x, y - radius - 4 / scale);
    ctx.font = `500 ${10 / scale}px JetBrains Mono`;
    ctx.fillStyle = count > 0 ? '#34d399' : '#7a82a0';
    ctx.fillText(String(count), x, y + radius + 6 / scale);
  }, [color]);

  const linkWidth = useCallback((link: CityLink) => {
    const id = (end: CityLink['source']): number => (typeof end === 'object' ? end.id : Number(end));
    const [s, t] = [id(link.source), id(link.target)];
    return 1 + Math.min(5, transitBetween(simRef.current?.edge_counts, s, t) / 40);
  }, []);

  return (
    <section className={`city-panel city-panel-${cityKey}`}>
      <div className="city-panel-header">
        <div>
          <h2>{title}</h2>
          <span>{subtitle}</span>
        </div>
        <div className="city-status">
          <span style={{ color }}>{city.sim?.active_transit ?? '--'}</span>
          transit
        </div>
      </div>
      <div className="city-graph">
        <ForceGraph2D<CityNode, object>
          ref={graphRef}
          graphData={graphData}
          nodeRelSize={4}
          nodeColor={node => (node.isTarget ? '#f5a623' : color)}
          linkColor={() => 'rgba(255,255,255,0.12)'}
          linkWidth={linkWidth}
          nodeCanvasObjectMode={() => 'replace'}
          nodeCanvasObject={paintNode}
          d3AlphaDecay={0.028}
          d3VelocityDecay={0.38}
          cooldownTicks={120}
          onEngineStop={() => graphRef.current?.zoomToFit(350, 44)}
          backgroundColor="transparent"
        />
      </div>
    </section>
  );
}
