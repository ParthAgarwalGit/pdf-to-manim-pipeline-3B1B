'use client';

import { ArrowRight } from 'lucide-react';
import { type FormEvent, useState } from 'react';
import { accessErrorMessage } from '@/lib/client/access';
import { OFFLINE_MESSAGE } from '@/lib/client/api';
import { Button } from './button';

/** POST /api/session {code}; on success go to `next` (already checked server-side to be a same-site path). */
export function AccessForm({ next }: { next: string }) {
  const [code, setCode] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const onSubmit = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (!code.trim()) {
      setError('Enter the access code.');
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const res = await fetch('/api/session', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ code }),
      });
      if (res.ok) {
        // A full navigation, so the next page renders with the new cookie.
        window.location.replace(next);
        return;
      }
      setError(accessErrorMessage(res.status));
    } catch {
      setError(OFFLINE_MESSAGE);
    }
    setBusy(false);
  };

  return (
    <form onSubmit={onSubmit} noValidate className="mt-6">
      <label htmlFor="access-code" className="mb-2 block text-sm font-medium text-fg">
        Access code
      </label>
      <input
        id="access-code"
        name="code"
        type="text"
        value={code}
        onChange={(e) => setCode(e.target.value)}
        autoComplete="off"
        autoCapitalize="off"
        autoCorrect="off"
        spellCheck={false}
        autoFocus
        aria-invalid={error ? true : undefined}
        aria-describedby={error ? 'access-error' : undefined}
        className={`h-12 w-full rounded-lg border bg-bg px-4 font-mono text-base tracking-wide text-fg transition-colors placeholder:text-muted/70 hover:border-border-strong ${
          error ? 'border-red/60' : 'border-border'
        }`}
        placeholder="your-invite-code"
      />
      <div aria-live="polite" className="min-h-6">
        {error ? (
          <p id="access-error" className="mt-2 text-sm text-red">
            {error}
          </p>
        ) : null}
      </div>
      <Button type="submit" size="lg" className="mt-3 w-full" disabled={busy}>
        {busy ? 'Checking…' : 'Continue'}
        {busy ? null : <ArrowRight aria-hidden="true" />}
      </Button>
    </form>
  );
}
