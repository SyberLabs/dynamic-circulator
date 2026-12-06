import { useEffect, useMemo, useState } from 'react';
import type { ReactElement } from 'react';
import ForceGraph2D from 'react-force-graph-2d';
import { BarList, Brand, ControlSection, Inspector, Loading, SliderField, SponsorPicker, StatsBar } from '../components/UIControls';
import { fetchJson, interventionMatrices, sponsorTarget } from '../lib';
import type { SponsorMode, Topology } from '../lib';

interface Diagnostic {
  alignment: number[];
  transition_matrix: number[][];
  row_entropy: number[];
  effective_rank: number[];
  mixing_time: number;
}

interface InspectorNode {
  id: number;
  name: string;
  color: string;
  val: number;
}

interface ProbLink {
  source: number;
  target: number;
  width: number;
  particles: number;
}

const SPONSOR_NOTES = {
  none: 'Topology only.',
  beta: 'Alignment-coupled amplification.',
  friction: 'Alignment-independent reduction.',
};

function nodeColor(alignment: number, selected: boolean): string {
  if (selected) return '#f5a623';
  if (alignment > 0.5) return '#4f8ef5';
  return alignment > 0.1 ? '#9b6cf7' : '#4b5563';
}

function NodeDetails({ id, topology, diag, onClose }: { id: number; topology: Topology; diag: Diagnostic; onClose: () => void }): ReactElement {
  const row = diag.transition_matrix[id] ?? [];
  const bars = topology.labels
    .map((label, j) => ({ label, prob: row[j] ?? 0 }))
    .filter(x => x.prob > 0.0005)
    .sort((a, b) => b.prob - a.prob)
    .map(x => ({ label: x.label, value: `${(x.prob * 100).toFixed(1)}%`, fraction: x.prob }));
  return (
    <Inspector
      title={topology.labels[id] ?? ''}
      onClose={onClose}
      heading="Outbound P"
      bars={bars}
      rows={[
        ['Alignment', (diag.alignment[id] ?? 0).toFixed(4), 'var(--blue)'],
        ['Row Entropy', `${(diag.row_entropy[id] ?? 0).toFixed(4)} bits`, 'var(--purple)'],
        ['Effective Rank', (diag.effective_rank[id] ?? 0).toFixed(2), 'var(--green)'],
      ]}
    />
  );
}

export default function BaseSystem(): ReactElement {
  const [topology, setTopology] = useState<Topology | null>(null);
  const [diag, setDiag] = useState<Diagnostic | null>(null);
  const [selected, setSelected] = useState<number | null>(null);
  const [intent, setIntent] = useState<string | null>(null);
  const [temperature, setTemperature] = useState(1.0);
  const [sponsor, setSponsor] = useState<SponsorMode>('none');

  useEffect(() => {
    fetchJson<Topology>('/api/topology')
      .then(topo => {
        setTopology(topo);
        setIntent(Object.keys(topo.intentPresets)[0] ?? null);
      })
      .catch(console.error);
  }, []);

  useEffect(() => {
    const telemetry = intent === null ? undefined : topology?.intentPresets[intent];
    if (!topology || !telemetry) return;
    const target = sponsorTarget(topology.labels);
    fetchJson<Diagnostic>('/api/diagnostic', {
      telemetry,
      temperature,
      node_bias: topology.nodeBias,
      ...interventionMatrices(topology.N, { mode: sponsor, source: Math.min(1, topology.N - 1), target }),
    })
      .then(setDiag)
      .catch(console.error);
  }, [intent, temperature, sponsor, topology]);

  const graphData = useMemo(() => {
    if (!topology || !diag) return { nodes: [], links: [] };
    const nodes = topology.labels.map((name, id) => {
      const align = diag.alignment[id] ?? 0;
      const isSelected = selected === id;
      return { id, name, color: nodeColor(align, isSelected), val: 1 + Math.max(0, Math.min(align, 1)) * 1.8 + (isSelected ? 0.8 : 0) };
    });
    const links = diag.transition_matrix.flatMap((row, source) => row.flatMap((prob, target) =>
      (topology.adjacencyMask[source]?.[target] ?? 0) > 0 && prob > 0.001
        ? [{ source, target, width: Math.max(1, prob * 4), particles: Math.floor(prob * 10) }]
        : []));
    return { nodes, links };
  }, [topology, diag, selected]);

  if (!topology || !diag) return <Loading message="Loading kernel inspector..." />;
  const meanEntropy = diag.row_entropy.reduce((a, b) => a + b, 0) / topology.N;

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <Brand title="Kernel Inspector" subtitle="Transition Matrix View" />
        <StatsBar stats={[
          ['Mean Entropy', meanEntropy.toFixed(3), 'blue'],
          ['Mixing Time', diag.mixing_time < 0 ? 'inf' : diag.mixing_time.toFixed(0), 'amber'],
        ]} />
        <div className="sidebar-content">
          <ControlSection title="Agent Intent">
            <div className="chip-row">
              {Object.keys(topology.intentPresets).map(name => (
                <button type="button" key={name} className={`chip ${intent === name ? 'active' : ''}`}
                  onClick={() => setIntent(name)} aria-pressed={intent === name}>
                  {name}
                </button>
              ))}
            </div>
          </ControlSection>
          <ControlSection title="Exploration Tau">
            <SliderField label="Route softness" range={[0.01, 5, 0.01]} value={temperature}
              valueLabel={`tau ${temperature.toFixed(2)}`} ends={['Deterministic', 'Exploratory']} onChange={setTemperature} />
          </ControlSection>
          <ControlSection title="Intervention Channel">
            <SponsorPicker value={sponsor} onChange={setSponsor} notes={SPONSOR_NOTES} />
          </ControlSection>
          <ControlSection title="Node Alignment">
            <BarList color="var(--blue)" bars={topology.labels.map((label, i) => ({
              label, value: (diag.alignment[i] ?? 0).toFixed(3), fraction: diag.alignment[i] ?? 0,
            }))} />
          </ControlSection>
          <div className="insight-box">
            Click any node to inspect its transition probabilities, entropy, and effective rank.
          </div>
        </div>
      </aside>
      <main className="graph-area">
        <ForceGraph2D<InspectorNode, ProbLink>
          graphData={graphData}
          nodeLabel="name"
          nodeColor="color"
          nodeRelSize={4}
          linkColor={() => 'rgba(255,255,255,0.08)'}
          linkWidth={link => link.width}
          linkDirectionalParticles={link => link.particles}
          linkDirectionalParticleSpeed={0.005}
          linkDirectionalParticleWidth={2}
          d3AlphaDecay={0.03}
          d3VelocityDecay={0.3}
          backgroundColor="transparent"
          onNodeClick={node => setSelected(prev => (prev === node.id ? null : node.id))}
          onBackgroundClick={() => setSelected(null)}
        />
        {selected !== null && <NodeDetails id={selected} topology={topology} diag={diag} onClose={() => setSelected(null)} />}
      </main>
    </div>
  );
}
