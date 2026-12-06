import { useCallback, useEffect, useState } from 'react';
import type { CSSProperties, ReactElement, ReactNode } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  Activity, BrainCircuit, Building2, GitCompareArrows, Landmark, Network, Plane, Route, ShoppingBag, Waypoints,
} from 'lucide-react';
import type { LucideIcon } from 'lucide-react';
import { fetchJson } from '../lib';

interface PresetMeta {
  name: string;
  description: string;
  undirected: boolean;
  nodeCount: number;
}

type PresetState =
  | { kind: 'loading' }
  | { kind: 'error' }
  | { kind: 'ready'; presets: Record<string, PresetMeta> };

const PRESET_STYLE: Record<string, { accent: string; Icon: LucideIcon }> = {
  mall: { accent: '#4f8ef5', Icon: ShoppingBag },
  airport: { accent: '#34d399', Icon: Plane },
  museum: { accent: '#9b6cf7', Icon: Landmark },
  supply_chain: { accent: '#f5a623', Icon: Route },
  wheel_city: { accent: '#f5a623', Icon: Building2 },
  rhizome_city: { accent: '#34d399', Icon: Network },
  neural_dense: { accent: '#9b6cf7', Icon: BrainCircuit },
  social_media: { accent: '#ef4444', Icon: Waypoints },
};

interface PortCard {
  route: string;
  kicker: string;
  title: string;
  accent: string;
  Icon: LucideIcon;
  body: string;
}

const TOPOLOGY_VIEWS: PortCard[] = [
  {
    route: '/base', kicker: 'Inspector', title: 'Kernel Inspector', accent: '#4f8ef5', Icon: Waypoints,
    body: 'Change agent intent and exploration temperature to see how the transition matrix reshapes local route probabilities.',
  },
  {
    route: '/mall', kicker: 'Simulator', title: 'Agent Flow Simulator', accent: '#34d399', Icon: Activity,
    body: 'Adjust population size, agent mix, and intervention channel to watch live occupancy and edge traffic respond.',
  },
];

const FIXED_LABS: PortCard[] = [
  {
    route: '/compare', kicker: 'Lab', title: 'Topology Comparison', accent: '#f5a623', Icon: GitCompareArrows,
    body: 'Run the same agent mix through two graph structures to compare congestion, mixing, entropy, and intervention response.',
  },
];

const accentStyle = (accent: string): CSSProperties => ({ '--accent': accent } as CSSProperties);

function PortCards({ cards }: { cards: PortCard[] }): ReactElement {
  const navigate = useNavigate();
  return (
    <div className="hub-port-grid">
      {cards.map(({ route, kicker, title, accent, Icon, body }) => (
        <button key={route} type="button" className="hub-port-card" style={accentStyle(accent)}
          onClick={() => { void navigate(route); }}>
          <span className="hub-card-kicker">{kicker}</span>
          <span className="hub-card-title"><Icon size={18} />{title}</span>
          <span className="hub-card-copy">{body}</span>
          <span className="hub-card-action">Open</span>
        </button>
      ))}
    </div>
  );
}

function Section({ title, detail, children }: { title: string; detail: string; children: ReactNode }): ReactElement {
  return (
    <section className="hub-section">
      <div className="hub-group-label">
        <strong>{title}</strong>
        <span>{detail}</span>
      </div>
      {children}
    </section>
  );
}

function PresetGrid({ presets, active, loading, onSelect }: {
  presets: Record<string, PresetMeta>; active: string; loading: string | null; onSelect: (key: string) => void;
}): ReactElement {
  if (Object.keys(presets).length === 0) return <div className="hub-empty">No presets returned from server.</div>;
  return (
    <div className="hub-preset-grid">
      {Object.entries(presets).map(([key, meta]) => {
        const { accent, Icon } = PRESET_STYLE[key] ?? { accent: '#7a82a0', Icon: Waypoints };
        return (
          <button key={key} type="button" className={`hub-preset-card ${active === key ? 'active' : ''}`}
            style={accentStyle(accent)} onClick={() => { onSelect(key); }} aria-pressed={active === key} disabled={loading !== null}>
            <Icon size={22} />
            <strong>{meta.name}</strong>
            <span>{meta.description}</span>
            <em>{meta.nodeCount} nodes<i>{meta.undirected ? 'undirected' : 'directed'}</i></em>
            {loading === key && <b className="hub-card-spinner" aria-label="Loading preset" />}
          </button>
        );
      })}
    </div>
  );
}

export default function ControlHub(): ReactElement {
  const [presets, setPresets] = useState<PresetState>({ kind: 'loading' });
  const [active, setActive] = useState('mall');
  const [activeName, setActiveName] = useState('Enterprise Mall');
  const [loading, setLoading] = useState<string | null>(null);

  const fetchPresets = useCallback((attempt: number) => {
    setPresets({ kind: 'loading' });
    fetchJson<Record<string, PresetMeta>>('/api/topology/presets')
      .then(data => { setPresets({ kind: 'ready', presets: data }); })
      .catch(() => {
        if (attempt >= 4) setPresets({ kind: 'error' });
        else window.setTimeout(() => { fetchPresets(attempt + 1); }, 500 * 2 ** attempt);
      });
  }, []);

  useEffect(() => {
    fetchPresets(0);
    fetchJson<{ presetName: string }>('/api/topology')
      .then(d => { setActiveName(d.presetName); })
      .catch(() => undefined);
  }, [fetchPresets]);

  const select = (key: string): void => {
    if (key === active && loading === null) return;
    setLoading(key);
    fetchJson<{ presetName: string }>('/api/topology/load', { preset: key })
      .then(data => {
        setActiveName(data.presetName);
        setActive(key);
      })
      .catch((e: unknown) => { console.error('Topology load failed:', e); })
      .finally(() => { setLoading(null); });
  };

  const presetArea = {
    loading: <div className="hub-preset-grid">{[1, 2, 3, 4].map(i => <div key={i} className="hub-preset-card skeleton" />)}</div>,
    error: (
      <div className="hub-error">
        <strong>Backend unreachable</strong>
        <span>Could not load topology presets. Start the FastAPI server and retry.</span>
        <button type="button" onClick={() => { fetchPresets(0); }}>Retry Connection</button>
      </div>
    ),
    ready: presets.kind === 'ready' && <PresetGrid presets={presets.presets} active={active} loading={loading} onSelect={select} />,
  }[presets.kind];

  return (
    <main className="hub-shell">
      <header className="hub-hero">
        <span>SyberLabs · Towards a Dynamic Topology</span>
        <h1>Dynamic Circulator</h1>
        <p>
          A circulation kernel: agents route over a weighted graph by telemetry-conditioned
          transition probabilities that co-evolve with where the agents have been. Choose a
          graph, then inspect its transition field or run live agent flow.
        </p>
      </header>
      <Section title="Choose Topology" detail="Feeds the Kernel Inspector and Agent Flow Simulator.">
        {presetArea}
        {presets.kind !== 'error' && <div className="hub-active">Active environment: <strong>{activeName}</strong></div>}
      </Section>
      <Section title="Topology-Driven Views" detail="These views consume the topology selected above.">
        <PortCards cards={TOPOLOGY_VIEWS} />
      </Section>
      <Section title="Fixed Scenario Labs" detail="Self-contained labs with fixed comparison graphs.">
        <PortCards cards={FIXED_LABS} />
      </Section>
    </main>
  );
}
