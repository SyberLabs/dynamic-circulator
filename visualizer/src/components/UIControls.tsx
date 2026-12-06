import type { CSSProperties, ReactElement, ReactNode } from 'react';
import { rebalance } from '../lib';
import type { Group, SponsorMode } from '../lib';

type Tone = 'blue' | 'green' | 'purple' | 'amber' | 'red';

const MONO = 'JetBrains Mono';

export function ControlSection({ title, description, children }: { title: string; description?: string; children: ReactNode }): ReactElement {
  return (
    <section className="control-section">
      <div className="section-heading">{title}</div>
      {description !== undefined && <p className="control-description">{description}</p>}
      {children}
    </section>
  );
}

interface SliderFieldProps {
  label: string;
  range: [min: number, max: number, step: number];
  value: number;
  onChange: (value: number) => void;
  ends: [minLabel: string, maxLabel: string];
  valueLabel: string;
  tone?: Tone;
}

export function SliderField({ label, range: [min, max, step], value, onChange, ends, valueLabel, tone = 'blue' }: SliderFieldProps): ReactElement {
  const pct = Math.max(0, Math.min(100, ((value - min) / (max - min)) * 100));
  const style = { '--pct': `${pct}%`, '--slider-color': `var(--${tone})` } as CSSProperties;
  return (
    <label className="slider-field">
      <div className="slider-field-head">
        <span>{label}</span>
        <strong>{valueLabel}</strong>
      </div>
      <input type="range" min={min} max={max} step={step} value={value} style={style}
        onChange={event => onChange(parseFloat(event.target.value))} />
      <div className="slider-meta">
        <span>{ends[0]}</span>
        <span>{ends[1]}</span>
      </div>
    </label>
  );
}

export function StatusBanner({ tone, children }: { tone: Tone; children: ReactNode }): ReactElement {
  return <div className={`status-banner tone-${tone}`}>{children}</div>;
}

export function StatsBar({ stats }: { stats: [label: string, value: string, tone: Tone][] }): ReactElement {
  return (
    <div className="stats-bar">
      {stats.map(([label, value, tone]) => (
        <div key={label} className="stat-pill">
          <div className="label">{label}</div>
          <div className={`value ${tone}`}>{value}</div>
        </div>
      ))}
    </div>
  );
}

export function Brand({ title, subtitle }: { title: string; subtitle: string }): ReactElement {
  return (
    <div className="sidebar-brand" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start' }}>
      <div>
        <h1>{title}</h1>
        <p>{subtitle}</p>
      </div>
      <button
        type="button"
        onClick={() => window.open('/api/export?format=csv', '_blank')}
        style={{
          background: 'rgba(255,255,255,0.05)', border: '1px solid rgba(255,255,255,0.1)', color: '#f0f2f8',
          padding: '6px 10px', borderRadius: 6, fontSize: 10, fontWeight: 600, cursor: 'pointer',
          fontFamily: 'Inter', textTransform: 'uppercase', letterSpacing: '0.04em',
        }}
      >
        Export State
      </button>
    </div>
  );
}

export function Loading({ message }: { message: ReactNode }): ReactElement {
  return (
    <div className="loading-screen">
      <div className="loading-ring" />
      <span>{message}</span>
    </div>
  );
}

const SPONSOR_OPTIONS: [mode: SponsorMode, title: string, tone: string][] = [
  ['none', 'Baseline', 'blue'],
  ['beta', 'Preference Bias (beta)', 'purple'],
  ['friction', 'Friction Reduction', 'amber'],
];

export function SponsorPicker({ value, onChange, notes }: {
  value: SponsorMode;
  onChange: (mode: SponsorMode) => void;
  notes: Record<SponsorMode, string>;
}): ReactElement {
  return (
    <div className="sponsor-cards">
      {SPONSOR_OPTIONS.map(([mode, title, tone]) => (
        <button key={mode} type="button" className={`sponsor-card ${value === mode ? `active-${tone}` : ''}`}
          onClick={() => onChange(mode)} aria-pressed={value === mode}>
          <div className="sponsor-dot" />
          <div className="sponsor-text">
            <strong>{title}</strong>
            <span>{notes[mode]}</span>
          </div>
        </button>
      ))}
    </div>
  );
}

export function GroupMixer({ groups, onChange }: { groups: Group[]; onChange: (groups: Group[]) => void }): ReactElement {
  return (
    <>
      <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
        {groups.map((group, index) => {
          const pct = `${group.pct * 100}%`;
          const style = {
            '--pct': pct,
            background: `linear-gradient(to right, ${group.color} 0%, ${group.color} ${pct}, var(--border-mid) ${pct})`,
          } as CSSProperties;
          return (
            <div key={group.name}>
              <div className="compare-group-row">
                <span style={{ color: group.color }}>{group.name}</span>
                <strong>{Math.round(group.pct * 100)}%</strong>
              </div>
              <input type="range" min="0" max="1" step="0.01" value={group.pct} style={style}
                onChange={event => onChange(rebalance(groups, index, parseFloat(event.target.value)))} />
            </div>
          );
        })}
      </div>
      <div style={{ display: 'flex', height: 6, borderRadius: 3, overflow: 'hidden', marginTop: 14, gap: 1 }}>
        {groups.map(g => (
          <div key={g.name} style={{ flex: g.pct, background: g.color, transition: 'flex 0.3s ease', minWidth: g.pct > 0.01 ? 2 : 0 }} />
        ))}
      </div>
    </>
  );
}

export interface Bar {
  label: string;
  value: string;
  fraction: number;
}

export function BarList({ bars, color }: { bars: Bar[]; color: string }): ReactElement {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 5 }}>
      {bars.map(bar => (
        <div key={bar.label}>
          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 10, marginBottom: 2 }}>
            <span style={{ color: 'var(--text-secondary)' }}>{bar.label}</span>
            <span style={{ fontFamily: MONO, color }}>{bar.value}</span>
          </div>
          <div style={{ height: 3, background: 'var(--border-mid)', borderRadius: 2 }}>
            <div style={{
              height: '100%', width: `${Math.max(0, Math.min(bar.fraction, 1)) * 100}%`,
              background: color, borderRadius: 2, transition: 'width 0.2s ease',
            }} />
          </div>
        </div>
      ))}
    </div>
  );
}

export function Inspector({ title, rows, heading, bars, onClose }: {
  title: string;
  rows: [label: string, value: string, color: string][];
  heading: string;
  bars: Bar[];
  onClose: () => void;
}): ReactElement {
  return (
    <div style={{
      position: 'absolute', top: 20, left: 20, zIndex: 100, background: 'var(--bg-panel)',
      border: '1px solid var(--border-bright)', borderRadius: 'var(--radius-md)', padding: '16px 18px',
      minWidth: 220, boxShadow: '0 8px 32px rgba(0,0,0,0.6)', animation: 'fadeIn 0.15s ease',
    }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
        <h3 style={{ fontSize: 13, fontWeight: 600, color: 'var(--amber)' }}>{title}</h3>
        <button type="button" aria-label="Close node inspector" onClick={onClose} style={{
          background: 'none', border: 'none', color: 'var(--text-muted)', cursor: 'pointer', fontSize: 16, lineHeight: 1, padding: 0,
        }}>×</button>
      </div>
      <div style={{ display: 'flex', flexDirection: 'column', gap: 6, marginBottom: 14 }}>
        {rows.map(([label, value, color]) => (
          <div key={label} style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, padding: '3px 0', borderBottom: '1px solid var(--border-dim)' }}>
            <span style={{ color: 'var(--text-secondary)' }}>{label}</span>
            <span style={{ fontFamily: MONO, color }}>{value}</span>
          </div>
        ))}
      </div>
      <div style={{ fontSize: 10, textTransform: 'uppercase', letterSpacing: '0.08em', color: 'var(--text-muted)', fontWeight: 600, marginBottom: 8 }}>
        {heading}
      </div>
      <BarList bars={bars} color="var(--text-primary)" />
    </div>
  );
}
