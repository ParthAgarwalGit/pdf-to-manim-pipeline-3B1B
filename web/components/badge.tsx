import { STATUS_LABELS } from '@/lib/client/phases';
import type { Tone } from '@/lib/client/status';
import type { JobStatus } from '@/lib/types';

// Cancelled and expired use the faint colour for the ring and dot; their text stays muted so it
// keeps AA contrast.
const STATUS_STYLES: Record<JobStatus, { badge: string; dot: string; pulse?: boolean }> = {
  uploading: { badge: 'border-yellow/35 bg-yellow/10 text-yellow', dot: 'bg-yellow' },
  queued: { badge: 'border-muted/35 bg-muted/10 text-muted', dot: 'bg-muted' },
  running: { badge: 'border-blue/40 bg-blue/10 text-blue', dot: 'bg-blue text-blue', pulse: true },
  done: { badge: 'border-green/40 bg-green/10 text-green', dot: 'bg-green' },
  failed: { badge: 'border-red/40 bg-red/10 text-red', dot: 'bg-red' },
  cancelled: { badge: 'border-faint/50 text-muted', dot: 'bg-faint' },
  expired: { badge: 'border-faint/50 text-muted', dot: 'bg-faint' },
};

export function StatusBadge({ status, className = '' }: { status: JobStatus; className?: string }) {
  const s = STATUS_STYLES[status];
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium whitespace-nowrap ${s.badge} ${className}`}
    >
      <Dot className={s.dot} pulse={s.pulse} />
      {STATUS_LABELS[status]}
    </span>
  );
}

const TONE_DOT: Record<Tone, string> = {
  green: 'bg-green text-green',
  blue: 'bg-blue text-blue',
  gold: 'bg-gold text-gold',
  faint: 'bg-faint text-faint',
};

/** A small round status dot; `pulse` adds a soft outward ring (still under reduced motion). */
export function Dot({ className = '', pulse = false, tone }: { className?: string; pulse?: boolean; tone?: Tone }) {
  return (
    <span
      aria-hidden="true"
      className={`inline-block size-1.5 shrink-0 rounded-full ${tone ? TONE_DOT[tone] : ''} ${pulse ? 'pulse-dot' : ''} ${className}`}
    />
  );
}
