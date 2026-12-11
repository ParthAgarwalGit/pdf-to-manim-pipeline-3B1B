'use client';

import { LogOut } from 'lucide-react';
import { useRouter } from 'next/navigation';
import { useState } from 'react';
import { Button } from './button';

/** DELETE /api/session, then back to the landing page. */
export function SignOutButton() {
  const router = useRouter();
  const [busy, setBusy] = useState(false);
  const signOut = async () => {
    setBusy(true);
    try {
      await fetch('/api/session', { method: 'DELETE' });
    } catch {
      // Even offline, leaving is the right outcome; the cookie expires on its own.
    }
    router.replace('/');
    router.refresh(); // drop any cached studio pages rendered with the old cookie
  };
  return (
    <Button variant="ghost" size="sm" onClick={signOut} disabled={busy}>
      <LogOut aria-hidden="true" />
      {busy ? 'Signing out…' : 'Sign out'}
    </Button>
  );
}
