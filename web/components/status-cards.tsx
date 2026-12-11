'use client';

import { Cpu, ListOrdered, Wallet } from 'lucide-react';
import type { StudioStatus } from '@/lib/client/api';
import { formatBudget, formatIstDay, formatRelative, formatUsd } from '@/lib/client/format';
import { useNow } from '@/lib/client/hooks';
import { rendererSummary } from '@/lib/client/status';
import { Dot } from './badge';
import { Stat } from './stat';

/** Spent (solid) and reserved-but-unspent (hatched) out of today's cap. */
export function BudgetMeter({ budget }: { budget: StudioStatus['budget'] }) {
  const cap = Math.max(budget.capUsd, 0.01);
  const spent = Math.min(1, Math.max(0, budget.spentTodayUsd / cap));
  const committed = Math.min(1, Math.max(spent, budget.committedTodayUsd / cap));
  const reserved = Math.max(0, budget.committedTodayUsd - budget.spentTodayUsd);
  return (
    <div>
      <div
        role="img"
        aria-label={`${formatUsd(budget.spentTodayUsd)} spent and ${formatUsd(reserved)} reserved of ${formatBudget(budget.capUsd)} today`}
        className="relative h-2.5 overflow-hidden rounded-full bg-surface-2"
      >
        <div className="hatch absolute inset-y-0 left-0 rounded-full" style={{ width: `${committed * 100}%` }} />
        <div className="absolute inset-y-0 left-0 rounded-full bg-blue" style={{ width: `${spent * 100}%` }} />
      </div>
      <div className="mt-2.5 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted">
        <span className="inline-flex items-center gap-1.5">
          <span aria-hidden="true" className="size-2 rounded-sm bg-blue" />
          Spent <span className="font-mono text-fg tabular-nums">{formatUsd(budget.spentTodayUsd)}</span>
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span aria-hidden="true" className="hatch size-2 rounded-sm border border-blue/50" />
          Reserved <span className="font-mono text-fg tabular-nums">{formatUsd(reserved)}</span>
        </span>
      </div>
    </div>
  );
}

export function StatusCards({ status, unavailable }: { status: StudioStatus | null; unavailable: boolean }) {
  const now = useNow(15_000);

  if (!status) {
    return (
      <div className="grid gap-4 md:grid-cols-3">
        {['Renderer', "Today's budget", 'Queue'].map((label) => (
          <Stat key={label} label={label} value={<span className="text-muted">{unavailable ? 'Unavailable' : 'Loading…'}</span>}>
            {unavailable ? 'The status could not be loaded. It retries every 20 seconds.' : null}
          </Stat>
        ))}
      </div>
    );
  }

  const r = rendererSummary(status.worker);
  const seen = status.worker.lastSeen && now !== null ? formatRelative(status.worker.lastSeen, now) : null;
  const waiting = status.queue.length;

  return (
    <div className="grid gap-4 md:grid-cols-3" aria-live="polite" aria-atomic="false">
      <Stat
        label="Renderer"
        icon={Cpu}
        value={
          <span className="inline-flex items-center gap-2">
            <Dot tone={r.tone} pulse={r.pulse} className="size-2" />
            {r.label}
          </span>
        }
      >
        {r.detail ? <span className="text-gold">{r.detail} · </span> : null}
        {status.worker.lastSeen ? <>Last seen {seen ?? '…'}</> : 'Not seen yet'}
      </Stat>

      <Stat
        label="Today's budget"
        icon={Wallet}
        value={
          <span className="font-mono">
            {formatUsd(status.budget.committedTodayUsd)}
            <span className="text-muted"> of {formatBudget(status.budget.capUsd)}</span>
          </span>
        }
      >
        <BudgetMeter budget={status.budget} />
        <p className="mt-2 font-mono text-xs text-muted">IST day · {formatIstDay(status.budget.day)}</p>
      </Stat>

      <Stat
        label="Queue"
        icon={ListOrdered}
        value={
          <span>
            <span className="font-mono">{waiting}</span> waiting
          </span>
        }
      >
        {status.worker.state === 'busy' ? 'One video is rendering now.' : 'Videos render one at a time, oldest first.'}
      </Stat>
    </div>
  );
}
