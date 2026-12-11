'use client';

import type { ReactNode } from 'react';

export interface SegmentOption<T extends string> {
  value: T;
  label: ReactNode;
  hint?: ReactNode;
}

/**
 * A row of mutually exclusive choices. Native radios underneath, so arrow keys, form semantics
 * and screen readers work as expected.
 */
export function SegmentedControl<T extends string>({
  name,
  legend,
  options,
  value,
  onChange,
  disabled = false,
  describedBy,
}: {
  name: string;
  legend: ReactNode;
  options: readonly SegmentOption<T>[];
  value: T;
  onChange: (value: T) => void;
  disabled?: boolean;
  describedBy?: string;
}) {
  return (
    <fieldset disabled={disabled} aria-describedby={describedBy} className="min-w-0">
      <legend className="mb-2 text-sm font-medium text-fg">{legend}</legend>
      <div
        className="grid gap-1 rounded-xl border border-border bg-bg p-1"
        style={{ gridTemplateColumns: `repeat(${options.length}, minmax(0, 1fr))` }}
      >
        {options.map((o) => {
          const checked = o.value === value;
          return (
            <label
              key={o.value}
              className={`flex cursor-pointer flex-col items-center justify-center rounded-lg px-3 py-2 text-center transition-colors has-[input:focus-visible]:outline-2 has-[input:focus-visible]:outline-offset-2 has-[input:focus-visible]:outline-blue has-[input:disabled]:cursor-not-allowed ${
                checked ? 'bg-surface-2 text-fg shadow-[inset_0_0_0_1px_var(--border-strong)]' : 'text-muted hover:text-fg'
              }`}
            >
              <input
                type="radio"
                name={name}
                value={o.value}
                checked={checked}
                onChange={() => onChange(o.value)}
                className="sr-only"
              />
              <span className="text-sm font-medium">{o.label}</span>
              {o.hint ? (
                <span className={`mt-0.5 font-mono text-xs tabular-nums ${checked ? 'text-blue' : 'text-muted'}`}>{o.hint}</span>
              ) : null}
            </label>
          );
        })}
      </div>
    </fieldset>
  );
}
