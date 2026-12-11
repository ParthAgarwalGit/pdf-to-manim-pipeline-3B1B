'use client';

import { useState } from 'react';
import { apiJson, isAuthError, redirectToAccess, type StudioStatus } from '@/lib/client/api';
import { usePolling } from '@/lib/client/hooks';
import { NewVideoForm } from './new-video-form';
import { StatusCards } from './status-cards';
import { YourVideos } from './your-videos';

const STATUS_POLL_MS = 20_000;

/** The studio's live parts: status cards polled every 20 s (visible tab only), the form and the list. */
export function StudioDashboard({ initialStatus }: { initialStatus: StudioStatus | null }) {
  const [status, setStatus] = useState<StudioStatus | null>(initialStatus);
  const [unavailable, setUnavailable] = useState(false);

  usePolling(
    async () => {
      try {
        setStatus(await apiJson<StudioStatus>('/api/status'));
        setUnavailable(false);
      } catch (err) {
        if (isAuthError(err)) redirectToAccess();
        else setUnavailable(true);
      }
    },
    STATUS_POLL_MS,
    true,
    { immediate: initialStatus === null },
  );

  return (
    <div className="grid gap-6">
      <section aria-label="Studio status">
        <StatusCards status={status} unavailable={unavailable && status === null} />
      </section>
      <div className="grid items-start gap-6 lg:grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)]">
        <NewVideoForm status={status} />
        <YourVideos />
      </div>
    </div>
  );
}
