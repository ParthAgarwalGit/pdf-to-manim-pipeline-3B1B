'use client';

import type { ReactNode } from 'react';

/** An on/off toggle with a label and help text (role="switch"). */
export function Switch({
  id,
  label,
  description,
  checked,
  onChange,
  disabled = false,
}: {
  id: string;
  label: ReactNode;
  description?: ReactNode;
  checked: boolean;
  onChange: (checked: boolean) => void;
  disabled?: boolean;
}) {
  const descId = description ? `${id}-help` : undefined;
  return (
    <div className="flex items-start justify-between gap-4">
      <div className="min-w-0">
        <label htmlFor={id} className="cursor-pointer text-sm font-medium text-fg">
          {label}
        </label>
        {description ? (
          <p id={descId} className="mt-0.5 text-sm text-muted">
            {description}
          </p>
        ) : null}
      </div>
      <button
        id={id}
        type="button"
        role="switch"
        aria-checked={checked}
        aria-describedby={descId}
        disabled={disabled}
        onClick={() => onChange(!checked)}
        className={`relative mt-0.5 inline-flex h-6 w-11 shrink-0 cursor-pointer items-center rounded-full border transition-colors disabled:cursor-not-allowed disabled:opacity-50 ${
          checked ? 'border-blue bg-blue' : 'border-border-strong bg-surface-2'
        }`}
      >
        <span
          aria-hidden="true"
          className={`inline-block size-4 rounded-full transition-transform motion-reduce:transition-none ${
            checked ? 'translate-x-[22px] bg-bg' : 'translate-x-[3px] bg-muted'
          }`}
        />
      </button>
    </div>
  );
}
