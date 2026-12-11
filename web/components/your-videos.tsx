'use client';

import { Film, RotateCcw, X } from 'lucide-react';
import Link from 'next/link';
import { useCallback, useEffect, useRef, useState } from 'react';
import { apiJson, errorMessage, isAuthError, type JobView, redirectToAccess } from '@/lib/client/api';
import { formatRelative } from '@/lib/client/format';
import { unsaveJobId, useNow, usePolling, useSavedJobIds } from '@/lib/client/hooks';
import { isActive, jobSummary } from '@/lib/client/phases';
import type { Job } from '@/lib/types';
import { StatusBadge } from './badge';
import { Button } from './button';
import { Card, CardHeader } from './card';

const POLL_MS = 15_000;

const fetchJobs = (key: string) => apiJson<{ jobs: Job[] }>(`/api/jobs?ids=${encodeURIComponent(key)}`);

function Thumbnail({ job, posterUrl }: { job: Job; posterUrl: string | null | undefined }) {
  const [broken, setBroken] = useState(false);
  return (
    <div className="relative aspect-video w-28 shrink-0 overflow-hidden rounded-lg border border-border bg-bg sm:w-32">
      {posterUrl && !broken ? (
        // A presigned storage URL that changes per request: next/image can't optimise it.
        // eslint-disable-next-line @next/next/no-img-element
        <img src={posterUrl} alt="" className="size-full object-cover" onError={() => setBroken(true)} />
      ) : (
        <div className="grid size-full place-items-center">
          <Film aria-hidden="true" className={`size-5 ${job.status === 'done' ? 'text-green' : 'text-faint'}`} />
        </div>
      )}
    </div>
  );
}

function VideoRow({ job, posterUrl, now }: { job: Job; posterUrl: string | null | undefined; now: number | null }) {
  return (
    <li className="group relative flex items-center gap-4 rounded-xl border border-border bg-surface-2/40 p-3 transition-colors hover:border-border-strong">
      <Thumbnail job={job} posterUrl={posterUrl} />
      <div className="min-w-0 flex-1">
        <Link
          href={`/jobs/${job.id}`}
          className="block truncate rounded-sm font-medium text-fg after:absolute after:inset-0 after:rounded-xl after:content-['']"
          title={job.title}
        >
          {job.title}
        </Link>
        <div className="mt-1.5 flex flex-wrap items-center gap-x-2 gap-y-1">
          <StatusBadge status={job.status} />
          <span className="text-xs text-muted">{jobSummary(job)}</span>
        </div>
        <p className="mt-1 font-mono text-xs text-muted tabular-nums">{now === null ? ' ' : formatRelative(job.createdAt, now)}</p>
      </div>
      <button
        type="button"
        onClick={() => unsaveJobId(job.id)}
        className="relative z-10 grid size-8 shrink-0 place-items-center self-start rounded-md text-muted hover:bg-surface-2 hover:text-fg"
        title="Remove from this list"
      >
        <X aria-hidden="true" className="size-4" />
        <span className="sr-only">Remove “{job.title}” from this list</span>
      </button>
    </li>
  );
}

/** The jobs created in this browser (ids in localStorage), polled while any is still active. */
export function YourVideos() {
  const ids = useSavedJobIds();
  const now = useNow(30_000);
  const [jobs, setJobs] = useState<Record<string, Job>>({});
  const [loadedKey, setLoadedKey] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [posters, setPosters] = useState<Record<string, string | null>>({});
  const posterRequested = useRef(new Set<string>());

  const key = ids ? ids.join(',') : null;

  const received = useCallback((forKey: string, data: { jobs: Job[] }) => {
    setJobs((prev) => {
      const next = { ...prev };
      for (const j of data.jobs) next[j.id] = j;
      return next;
    });
    setError(null);
    setLoadedKey(forKey);
  }, []);

  const failed = useCallback((forKey: string, err: unknown) => {
    if (isAuthError(err)) {
      redirectToAccess();
      return;
    }
    setError(errorMessage(err));
    setLoadedKey(forKey);
  }, []);

  const load = useCallback(async () => {
    if (!key) return;
    try {
      received(key, await fetchJobs(key));
    } catch (err) {
      failed(key, err);
    }
  }, [key, received, failed]);

  // Fetch whenever the saved list changes (a new video, a removal, another tab).
  useEffect(() => {
    if (!key) return;
    let current = true;
    fetchJobs(key).then(
      (data) => current && received(key, data),
      (err: unknown) => current && failed(key, err),
    );
    return () => {
      current = false;
    };
  }, [key, received, failed]);

  const visible = (ids ?? []).map((id) => jobs[id]).filter((j): j is Job => j !== undefined);
  const anyActive = visible.some((j) => isActive(j.status));
  usePolling(load, POLL_MS, anyActive);

  // Posters come with GET /api/jobs/:id (presigned for 6 h): fetch each finished video's once.
  useEffect(() => {
    for (const job of visible) {
      if (job.status !== 'done' || !job.video?.poster || posterRequested.current.has(job.id)) continue;
      posterRequested.current.add(job.id);
      apiJson<JobView>(`/api/jobs/${job.id}`)
        .then((view) => setPosters((p) => ({ ...p, [job.id]: view.media?.posterUrl ?? null })))
        .catch(() => setPosters((p) => ({ ...p, [job.id]: null })));
    }
  });

  let body;
  if (ids === null || (ids.length > 0 && loadedKey === null)) {
    body = (
      <ul aria-busy="true" className="grid gap-3">
        {[0, 1].map((i) => (
          <li key={i} className="h-[88px] animate-pulse rounded-xl border border-border bg-surface-2/40 motion-reduce:animate-none" />
        ))}
      </ul>
    );
  } else if (visible.length === 0) {
    body = error ? null : (
      <div className="flex flex-col items-center gap-3 rounded-xl border border-dashed border-border-strong px-6 py-12 text-center">
        <Film aria-hidden="true" className="size-6 text-faint" />
        <p className="text-sm text-muted">Videos you create in this browser appear here.</p>
      </div>
    );
  } else {
    body = (
      <ul className="grid gap-3">
        {visible.map((job) => (
          <VideoRow key={job.id} job={job} posterUrl={posters[job.id]} now={now} />
        ))}
      </ul>
    );
  }

  return (
    <Card>
      <CardHeader
        title="Your videos"
        description="Kept in this browser only. Removing one here doesn't delete the video."
      />
      {error ? (
        <div role="status" className="mb-3 flex flex-wrap items-center justify-between gap-2 text-sm text-red">
          <span>{error}</span>
          <Button variant="ghost" size="sm" onClick={() => void load()}>
            <RotateCcw aria-hidden="true" />
            Retry
          </Button>
        </div>
      ) : null}
      {body}
    </Card>
  );
}
