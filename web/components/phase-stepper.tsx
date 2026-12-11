import { Check } from 'lucide-react';
import { phaseStepStates } from '@/lib/client/phases';
import type { Phase } from '@/lib/types';

const STATE_TEXT = { done: 'done', current: 'in progress', upcoming: 'not started' } as const;

/** The pipeline phases as done / current / upcoming. Vertical on small screens, a row on wide ones. */
export function PhaseStepper({ presenter, current }: { presenter: boolean; current: Phase }) {
  const steps = phaseStepStates(presenter, current);
  return (
    <ol className="grid grid-cols-2 gap-x-4 gap-y-3 sm:grid-cols-3 md:flex md:gap-0">
      {steps.map((s, i) => {
        const last = i === steps.length - 1;
        return (
          <li
            key={s.phase}
            aria-current={s.state === 'current' ? 'step' : undefined}
            className="relative flex items-center gap-2.5 md:flex-1 md:flex-col md:gap-2"
          >
            {!last ? (
              <span
                aria-hidden="true"
                className={`absolute top-3 right-[calc(-50%+16px)] left-[calc(50%+16px)] hidden h-px md:block ${
                  s.state === 'done' ? 'bg-green/50' : 'bg-border'
                }`}
              />
            ) : null}
            <span
              aria-hidden="true"
              className={`relative grid size-6 shrink-0 place-items-center rounded-full border text-[11px] ${
                s.state === 'done'
                  ? 'border-green/60 bg-green/15 text-green'
                  : s.state === 'current'
                    ? 'step-current border-blue bg-blue/15 text-blue'
                    : 'border-border bg-surface-2 text-muted'
              }`}
            >
              {s.state === 'done' ? (
                <Check className="size-3.5" strokeWidth={3} />
              ) : s.state === 'current' ? (
                <span className="size-2 rounded-full bg-blue" />
              ) : (
                <span className="font-mono">{i + 1}</span>
              )}
            </span>
            <span
              className={`text-sm md:text-center md:text-xs ${
                s.state === 'current' ? 'font-medium text-fg' : s.state === 'done' ? 'text-muted' : 'text-muted/80'
              }`}
            >
              {s.label}
              <span className="sr-only">, {STATE_TEXT[s.state]}</span>
            </span>
          </li>
        );
      })}
    </ol>
  );
}
