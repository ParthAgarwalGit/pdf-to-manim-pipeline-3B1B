import type { ComponentType, ReactNode } from 'react';

/** A small status card: an uppercase mono label, a value, and supporting detail. */
export function Stat({
  label,
  icon: Icon,
  value,
  children,
}: {
  label: string;
  icon?: ComponentType<{ className?: string; 'aria-hidden'?: boolean | 'true' }>;
  value: ReactNode;
  children?: ReactNode;
}) {
  return (
    <div className="flex min-w-0 flex-col rounded-2xl border border-border bg-surface p-5">
      <div className="flex items-center gap-2 font-mono text-[11px] tracking-[0.14em] text-muted uppercase">
        {Icon ? <Icon aria-hidden="true" className="size-3.5" /> : null}
        {label}
      </div>
      <div className="mt-3 text-lg font-semibold text-fg tabular-nums">{value}</div>
      {children ? <div className="mt-2 text-sm text-muted">{children}</div> : null}
    </div>
  );
}
