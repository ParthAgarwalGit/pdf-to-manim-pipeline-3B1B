type Tone = 'blue' | 'green' | 'gold';

const FILL: Record<Tone, string> = { blue: 'bg-blue', green: 'bg-green', gold: 'bg-gold' };

/** A slim bar. `value` is 0–1; null shows an indeterminate sweep. */
export function ProgressBar({
  value,
  label,
  tone = 'blue',
  className = '',
}: {
  value: number | null;
  label: string;
  tone?: Tone;
  className?: string;
}) {
  const pct = value === null ? null : Math.round(Math.min(1, Math.max(0, value)) * 100);
  return (
    <div
      role="progressbar"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={pct ?? undefined}
      className={`relative h-2 overflow-hidden rounded-full bg-surface-2 ${className}`}
    >
      {pct === null ? (
        <div className={`progress-indeterminate absolute inset-y-0 left-0 w-2/5 rounded-full ${FILL[tone]}`} />
      ) : (
        <div
          className={`h-full rounded-full transition-[width] duration-300 motion-reduce:transition-none ${FILL[tone]}`}
          style={{ width: `${pct}%` }}
        />
      )}
    </div>
  );
}
