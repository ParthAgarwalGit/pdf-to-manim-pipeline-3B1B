'use client';

import { Check, Download, Link2, OctagonX, RotateCcw, X } from 'lucide-react';
import { type ReactNode, useCallback, useRef, useState } from 'react';
import {
  apiJson,
  errorMessage,
  isAuthError,
  type JobView as JobViewData,
  redirectToAccess,
  type StudioStatus,
} from '@/lib/client/api';
import { formatBudget, formatClock, formatDuration, formatRelative, formatUsd } from '@/lib/client/format';
import { useNow, usePolling } from '@/lib/client/hooks';
import { optionChips } from '@/lib/client/labels';
import { isActive, PHASE_LABELS } from '@/lib/client/phases';
import { queuedNote, rendererSummary } from '@/lib/client/status';
import type { Job } from '@/lib/types';
import { Dot, StatusBadge } from './badge';
import { Button, buttonClass, ButtonLink } from './button';
import { Card } from './card';
import { LocalTime } from './local-time';
import { PhaseStepper } from './phase-stepper';
import { ProgressBar } from './progress-bar';

const JOB_POLL_MS = 5_000;
const STATUS_POLL_MS = 20_000;

function Facts({ children }: { children: ReactNode }) {
  return (
    <dl className="grid gap-px overflow-hidden rounded-xl border border-border bg-border sm:grid-cols-2 lg:grid-cols-4">
      {children}
    </dl>
  );
}

function Fact({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="bg-surface-2 px-4 py-3">
      <dt className="font-mono text-[11px] tracking-[0.14em] text-muted uppercase">{label}</dt>
      <dd className="mt-1 text-sm font-medium text-fg tabular-nums">{children}</dd>
    </div>
  );
}

/** Cancel, behind a confirm step. POST /api/jobs/:id/cancel. */
function CancelControl({ job, onChange }: { job: Job; onChange: (job: Job) => void }) {
  const [confirming, setConfirming] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (job.cancelRequested) return null;

  const cancel = async () => {
    setBusy(true);
    setError(null);
    try {
      const res = await apiJson<{ job: Job }>(`/api/jobs/${job.id}/cancel`, { method: 'POST' });
      onChange(res.job);
      setConfirming(false);
    } catch (err) {
      if (isAuthError(err)) {
        redirectToAccess();
        return;
      }
      setError(errorMessage(err));
    }
    setBusy(false);
  };

  if (!confirming) {
    return (
      <Button variant="danger" size="sm" onClick={() => setConfirming(true)}>
        <X aria-hidden="true" />
        Cancel video
      </Button>
    );
  }
  return (
    <div role="group" aria-labelledby={`cancel-${job.id}`} className="rounded-xl border border-red/30 bg-red/5 p-4">
      <p id={`cancel-${job.id}`} className="text-sm text-fg">
        Cancel this video?{' '}
        {job.status === 'running'
          ? "The renderer stops at its next check-in; model usage so far still counts and the run can't be resumed."
          : 'It leaves the queue and its PDF is deleted.'}
      </p>
      <div className="mt-3 flex flex-wrap gap-2">
        <Button variant="danger" size="sm" onClick={cancel} disabled={busy}>
          {busy ? 'Cancelling…' : 'Yes, cancel it'}
        </Button>
        <Button variant="secondary" size="sm" onClick={() => setConfirming(false)} disabled={busy}>
          Keep it
        </Button>
      </div>
      {error ? (
        <p role="alert" className="mt-2 text-sm text-red">
          {error}
        </p>
      ) : null}
    </div>
  );
}

function RendererLine({ status, now }: { status: StudioStatus | null; now: number | null }) {
  if (!status) return <p className="text-sm text-muted">Checking the renderer…</p>;
  const r = rendererSummary(status.worker);
  const seen = status.worker.lastSeen && now !== null ? ` · last seen ${formatRelative(status.worker.lastSeen, now)}` : '';
  return (
    <p className="inline-flex items-center gap-2 text-sm text-muted">
      <Dot tone={r.tone} pulse={r.pulse} className="size-2" />
      Renderer: <span className="text-fg">{r.label}</span>
      {r.detail ? <span className="text-gold">({r.detail})</span> : null}
      {seen}
    </p>
  );
}

function QueuedPanel({
  job,
  position,
  status,
  now,
  onChange,
}: {
  job: Job;
  position: number | null;
  status: StudioStatus | null;
  now: number | null;
  onChange: (job: Job) => void;
}) {
  return (
    <Card className="grid gap-5">
      <p className="text-fg">
        {position ? (
          <>
            <span className="font-mono text-4xl font-semibold tabular-nums">#{position}</span>
            <span className="ml-2 text-lg text-muted">in the queue</span>
          </>
        ) : (
          <span className="text-lg">Waiting in the queue</span>
        )}
      </p>
      <div className="grid gap-2">
        <RendererLine status={status} now={now} />
        <p aria-live="polite" className="text-sm text-muted">
          {job.cancelRequested ? 'Cancelling…' : status ? queuedNote(status, job) : ' '}
        </p>
      </div>
      <div>
        <CancelControl job={job} onChange={onChange} />
      </div>
    </Card>
  );
}

function RunningPanel({ job, now, onChange }: { job: Job; now: number | null; onChange: (job: Job) => void }) {
  const started = job.startedAt ? Date.parse(job.startedAt) : NaN;
  const elapsed = now !== null && Number.isFinite(started) ? (now - started) / 1000 : null;
  const message = job.cancelRequested
    ? 'Cancelling… the renderer stops at its next check-in.'
    : (job.message ?? `${PHASE_LABELS[job.phase]}…`);
  return (
    <Card className="grid gap-6">
      <PhaseStepper presenter={job.options.presenter} current={job.phase} />
      <p aria-live="polite" className="text-fg">
        {message}
      </p>
      {job.scenesTotal ? (
        <div className="grid gap-2">
          <div className="flex justify-between text-sm">
            <span className="text-muted">Scenes rendered</span>
            <span className="font-mono text-fg tabular-nums">
              {job.scenesDone ?? 0} of {job.scenesTotal}
            </span>
          </div>
          <ProgressBar value={(job.scenesDone ?? 0) / job.scenesTotal} label="Scenes rendered" tone="green" />
        </div>
      ) : null}
      <Facts>
        <Fact label="Model usage so far">
          <span className="font-mono">
            {formatUsd(job.costUsd ?? 0)} <span className="text-muted">of {formatBudget(job.budgetUsd)}</span>
          </span>
        </Fact>
        <Fact label="Elapsed">
          <span className="font-mono">{elapsed === null ? '—' : formatDuration(elapsed)}</span>
        </Fact>
        <Fact label="Started">
          <LocalTime iso={job.startedAt} />
        </Fact>
        <Fact label="Phase">{PHASE_LABELS[job.phase]}</Fact>
      </Facts>
      <div>
        <CancelControl job={job} onChange={onChange} />
      </div>
    </Card>
  );
}

function CopyLinkButton() {
  const [state, setState] = useState<'idle' | 'copied' | 'failed'>('idle');
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(window.location.href);
      setState('copied');
    } catch {
      setState('failed');
    }
    setTimeout(() => setState('idle'), 2500);
  };
  return (
    <>
      <Button variant="secondary" onClick={copy}>
        {state === 'copied' ? <Check aria-hidden="true" /> : <Link2 aria-hidden="true" />}
        {state === 'copied' ? 'Link copied' : state === 'failed' ? "Couldn't copy the link" : 'Copy link to this page'}
      </Button>
      <span aria-live="polite" className="sr-only">
        {state === 'copied' ? 'Link copied' : ''}
      </span>
    </>
  );
}

function DonePanel({ view, onVideoError }: { view: JobViewData; onVideoError: () => void }) {
  const { job, media } = view;
  return (
    <div className="grid gap-6">
      {media ? (
        <video
          controls
          preload="metadata"
          playsInline
          poster={media.posterUrl ?? undefined}
          src={media.videoUrl}
          onError={onVideoError}
          className="aspect-video w-full rounded-2xl border border-border bg-black"
        />
      ) : (
        <div className="grid aspect-video w-full place-items-center rounded-2xl border border-border bg-black text-sm text-muted">
          The video file isn&apos;t available.
        </div>
      )}
      <div className="flex flex-wrap gap-2">
        {media ? (
          <a href={media.videoUrl} download className={buttonClass('primary')}>
            <Download aria-hidden="true" />
            Download
          </a>
        ) : null}
        <CopyLinkButton />
      </div>
      <Facts>
        <Fact label="Duration">
          <span className="font-mono">{formatClock(job.video?.seconds)}</span>
        </Fact>
        <Fact label="Scenes">
          <span className="font-mono">
            {job.report ? `${job.report.scenesOk} of ${job.report.scenesTotal} ok` : '—'}
          </span>
        </Fact>
        <Fact label="Model usage">
          <span className="font-mono">{formatUsd(job.costUsd)}</span>
        </Fact>
        <Fact label="Available until">
          <LocalTime iso={job.expiresAt} dateOnly />
        </Fact>
      </Facts>
      {job.report?.message ? (
        <p className="rounded-xl border border-border bg-surface p-4 text-sm leading-relaxed text-muted">{job.report.message}</p>
      ) : null}
    </div>
  );
}

function EndedPanel({ job }: { job: Job }) {
  const failed = job.status === 'failed';
  const raw = job.error ?? job.message;
  const detail = failed
    ? (raw ?? 'The render stopped with an error.')
    : raw && !/^cancel/i.test(raw)
      ? raw
      : 'The video was stopped before it finished.';
  return (
    <Card className="grid gap-5">
      <div className="flex gap-3">
        <OctagonX aria-hidden="true" className={`mt-0.5 size-5 shrink-0 ${failed ? 'text-red' : 'text-muted'}`} />
        <div className="min-w-0">
          <h2 className="font-semibold text-fg">{failed ? 'The render failed' : 'This video was cancelled'}</h2>
          <p className="mt-1 text-sm break-words text-muted">{detail}</p>
        </div>
      </div>
      <p className="font-mono text-sm text-muted tabular-nums">
        Model usage spent: <span className="text-fg">{formatUsd(job.costUsd ?? 0)}</span>
      </p>
      <div>
        <ButtonLink href="/studio">Start a new video</ButtonLink>
      </div>
    </Card>
  );
}

function UploadingPanel({ job, onChange }: { job: Job; onChange: (job: Job) => void }) {
  return (
    <Card className="grid gap-5">
      <div>
        <h2 className="font-semibold text-fg">Waiting for the PDF upload</h2>
        <p className="mt-1 text-sm text-muted">
          This video joins the queue once its PDF has uploaded. If the upload was interrupted, start a new video from the
          studio.
        </p>
      </div>
      <div className="flex flex-wrap gap-2">
        <ButtonLink href="/studio" variant="secondary" size="sm">
          Back to the studio
        </ButtonLink>
        <CancelControl job={job} onChange={onChange} />
      </div>
    </Card>
  );
}

/** One video's page: polls GET /api/jobs/:id every 5 s while it's active (visible tab only). */
export function JobView({ initial, retentionDays }: { initial: JobViewData; retentionDays: number }) {
  const [view, setView] = useState(initial);
  const [refreshError, setRefreshError] = useState<string | null>(null);
  const [studio, setStudio] = useState<StudioStatus | null>(null);
  const videoRetried = useRef(false);
  const now = useNow(1000);
  const { job } = view;
  const id = job.id;

  const refresh = useCallback(async () => {
    try {
      setView(await apiJson<JobViewData>(`/api/jobs/${id}`));
      setRefreshError(null);
    } catch (err) {
      if (isAuthError(err)) redirectToAccess();
      else setRefreshError(errorMessage(err));
    }
  }, [id]);

  usePolling(refresh, JOB_POLL_MS, isActive(job.status));
  usePolling(
    async () => {
      try {
        setStudio(await apiJson<StudioStatus>('/api/status'));
      } catch (err) {
        if (isAuthError(err)) redirectToAccess();
      }
    },
    STATUS_POLL_MS,
    job.status === 'queued',
    { immediate: true },
  );

  const onJobChange = (next: Job) =>
    setView((v) => ({ ...v, job: next, queuePosition: next.status === 'queued' ? v.queuePosition : null }));

  // Media links expire after 6 h: on a playback error, fetch fresh ones (once).
  const onVideoError = () => {
    if (videoRetried.current) return;
    videoRetried.current = true;
    void refresh();
  };

  let panel: ReactNode;
  switch (job.status) {
    case 'uploading':
      panel = <UploadingPanel job={job} onChange={onJobChange} />;
      break;
    case 'queued':
      panel = <QueuedPanel job={job} position={view.queuePosition} status={studio} now={now} onChange={onJobChange} />;
      break;
    case 'running':
      panel = <RunningPanel job={job} now={now} onChange={onJobChange} />;
      break;
    case 'done':
      panel = <DonePanel view={view} onVideoError={onVideoError} />;
      break;
    case 'failed':
    case 'cancelled':
      panel = <EndedPanel job={job} />;
      break;
    case 'expired':
      panel = (
        <Card className="grid gap-4">
          <p className="text-fg">
            This video was deleted after {retentionDays} {retentionDays === 1 ? 'day' : 'days'}.
          </p>
          <div>
            <ButtonLink href="/studio">Start a new video</ButtonLink>
          </div>
        </Card>
      );
      break;
  }

  return (
    <article className="grid gap-6">
      <header>
        <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
          <StatusBadge status={job.status} />
          <span className="text-sm text-muted">
            Created <LocalTime iso={job.createdAt} />
          </span>
        </div>
        <h1 className="mt-3 text-2xl font-semibold tracking-tight break-words text-fg sm:text-3xl">{job.title}</h1>
        <ul aria-label="Options" className="mt-4 flex flex-wrap gap-2">
          {optionChips(job.options).map((chip) => (
            <li key={chip} className="rounded-full border border-border bg-surface-2 px-3 py-1 font-mono text-xs text-muted">
              {chip}
            </li>
          ))}
        </ul>
      </header>

      {refreshError && isActive(job.status) ? (
        <div role="status" className="flex flex-wrap items-center gap-2 text-sm text-gold">
          <RotateCcw aria-hidden="true" className="size-4" />
          {refreshError} Retrying every few seconds.
        </div>
      ) : null}

      {panel}
    </article>
  );
}
