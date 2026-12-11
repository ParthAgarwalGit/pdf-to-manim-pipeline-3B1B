'use client';

import { ArrowRight, Info, RotateCcw } from 'lucide-react';
import { useRouter } from 'next/navigation';
import { type FormEvent, useEffect, useRef, useState } from 'react';
import {
  ApiError,
  apiJson,
  type CreatedJob,
  errorMessage,
  isAuthError,
  type JobView,
  putFile,
  redirectToAccess,
  type StudioStatus,
  UploadError,
  validatePdf,
} from '@/lib/client/api';
import { formatBudget, formatBytes } from '@/lib/client/format';
import { saveJobId } from '@/lib/client/hooks';
import { AUDIENCE_LABELS, lengthChoices, MODE_BLURBS, MODE_LABELS, VOICE_LABELS } from '@/lib/client/labels';
import {
  createErrorMessage,
  DEFAULT_OPTIONS,
  FALLBACK_LIMITS,
  lengthToValue,
  modeBudget,
  uploadErrorMessage,
  uploadUrlUsable,
  valueToLength,
  withMode,
} from '@/lib/client/new-video';
import { submitNote } from '@/lib/client/status';
import { AUDIENCES, MODES, VOICES } from '@/lib/options';
import type { Audience, Job, JobOptions } from '@/lib/types';
import { Button } from './button';
import { Card, CardHeader } from './card';
import { Dropzone } from './dropzone';
import { ProgressBar } from './progress-bar';
import { SegmentedControl } from './segmented-control';
import { Select } from './select';
import { Switch } from './switch';

/** A job created by POST /api/jobs whose PDF still has to arrive (or be submitted). */
interface Pending {
  job: Job;
  upload: CreatedJob['upload'];
  issuedAt: number;
  uploaded: boolean;
  linkExpired: boolean;
}

type Step =
  | { kind: 'idle' }
  | { kind: 'creating' }
  | { kind: 'uploading'; progress: number }
  | { kind: 'submitting' }
  | { kind: 'opening' }
  | { kind: 'error'; message: string; canRetry: boolean };

function cancelQuietly(id: string): void {
  apiJson(`/api/jobs/${id}/cancel`, { method: 'POST' }).catch(() => {});
}

/** POST /api/jobs/:id/submit. A 409 means an earlier submit already went through, or the PDF is missing. */
async function submitJob(id: string): Promise<Job> {
  try {
    return (await apiJson<{ job: Job }>(`/api/jobs/${id}/submit`, { method: 'POST' })).job;
  } catch (err) {
    if (!(err instanceof ApiError) || err.status !== 409) throw err;
    const { job } = await apiJson<JobView>(`/api/jobs/${id}`);
    if (job.status !== 'uploading') return job;
    throw new UploadError(0, "The PDF didn't reach storage. Try again.");
  }
}

function stepText(step: Step, file: File | null): { live: string; detail: string | null; value: number | null } | null {
  switch (step.kind) {
    case 'creating':
      return { live: 'Creating the job…', detail: null, value: null };
    case 'uploading': {
      const pct = Math.floor(step.progress * 20) * 5; // 5% steps keep the live region calm
      const detail = file ? `${formatBytes(file.size * step.progress)} of ${formatBytes(file.size)}` : null;
      return { live: `Uploading the PDF… ${pct}%`, detail, value: step.progress };
    }
    case 'submitting':
      return { live: 'Adding it to the queue…', detail: null, value: 1 };
    case 'opening':
      return { live: 'Queued. Opening your video…', detail: null, value: 1 };
    default:
      return null;
  }
}

export function NewVideoForm({ status }: { status: StudioStatus | null }) {
  const router = useRouter();
  const limits = status?.limits ?? FALLBACK_LIMITS;
  const [file, setFile] = useState<File | null>(null);
  const [fileError, setFileError] = useState<string | null>(null);
  const [options, setOptions] = useState<JobOptions>(DEFAULT_OPTIONS);
  const [step, setStep] = useState<Step>({ kind: 'idle' });
  const [pending, setPending] = useState<Pending | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const busy = step.kind === 'creating' || step.kind === 'uploading' || step.kind === 'submitting' || step.kind === 'opening';
  const locked = busy || pending !== null; // a created job keeps its file and options
  const budget = modeBudget(limits, options.mode);
  const note = status ? submitNote(status, budget) : null;
  const progress = stepText(step, file);

  useEffect(() => () => abortRef.current?.abort(), []); // leaving the page stops an upload

  useEffect(() => {
    if (!busy) return;
    const warn = (e: BeforeUnloadEvent) => e.preventDefault();
    window.addEventListener('beforeunload', warn);
    return () => window.removeEventListener('beforeunload', warn);
  }, [busy]);

  const set = <K extends keyof JobOptions>(key: K, value: JobOptions[K]) => setOptions((o) => ({ ...o, [key]: value }));

  const pick = (picked: File) => {
    const problem = validatePdf(picked, limits.maxPdfMb);
    setFileError(problem);
    setFile(problem ? null : picked);
    if (step.kind === 'error') setStep({ kind: 'idle' });
  };

  /** Create → PUT → submit, resuming from wherever `from` got to. */
  async function run(from: Pending | null, pdf: File) {
    let current = from;
    try {
      if (!current) {
        setStep({ kind: 'creating' });
        const created = await apiJson<CreatedJob>('/api/jobs', {
          method: 'POST',
          json: { fileName: pdf.name, bytes: pdf.size, options },
        });
        current = { job: created.job, upload: created.upload, issuedAt: Date.now(), uploaded: false, linkExpired: false };
        setPending(current);
      }
      if (!current.uploaded && from) {
        // A retry. The failed PUT may have stored the file before the connection dropped,
        // and storage refuses a second PUT to the same path, so check by submitting first.
        setStep({ kind: 'submitting' });
        try {
          const job = await submitJob(current.job.id);
          saveJobId(job.id);
          setStep({ kind: 'opening' });
          router.push(`/jobs/${job.id}`);
          return;
        } catch (err) {
          if (!(err instanceof UploadError && err.status === 0)) throw err; // 0: the PDF isn't there yet
        }
      }
      if (!current.uploaded) {
        setStep({ kind: 'uploading', progress: 0 });
        const ctrl = new AbortController();
        abortRef.current = ctrl;
        await putFile(current.upload.url, current.upload.headers, pdf, (f) => setStep({ kind: 'uploading', progress: f }), ctrl.signal);
        current = { ...current, uploaded: true };
        setPending(current);
      }
      setStep({ kind: 'submitting' });
      const job = await submitJob(current.job.id);
      saveJobId(job.id);
      setStep({ kind: 'opening' });
      router.push(`/jobs/${job.id}`);
    } catch (err) {
      if (isAuthError(err)) {
        redirectToAccess();
        return;
      }
      if (err instanceof UploadError && err.status === -1) return; // stopped because the page is closing
      if (!current) {
        setStep({ kind: 'error', message: createErrorMessage(err), canRetry: false });
        return;
      }
      if (err instanceof UploadError) {
        const expired = err.status === 403;
        setPending({ ...current, uploaded: false, linkExpired: current.linkExpired || expired });
        setStep({ kind: 'error', message: uploadErrorMessage(err), canRetry: true });
        return;
      }
      if (err instanceof ApiError && err.status === 413) {
        // The stored PDF was over the limit and the server deleted it: this job can't go on.
        cancelQuietly(current.job.id);
        setPending(null);
        setStep({ kind: 'error', message: err.message, canRetry: false });
        return;
      }
      setStep({ kind: 'error', message: errorMessage(err), canRetry: true });
    }
  }

  const onSubmit = (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (locked) return;
    if (!file) {
      setFileError('Choose a PDF first.');
      return;
    }
    void run(null, file);
  };

  const retry = () => {
    if (!file || busy) return;
    if (pending && !pending.uploaded && (pending.linkExpired || !uploadUrlUsable(pending.issuedAt, Date.now()))) {
      // The upload link is spent: let that job go and start a fresh one with the same file and options.
      cancelQuietly(pending.job.id);
      setPending(null);
      void run(null, file);
      return;
    }
    void run(pending, file);
  };

  const startOver = () => {
    if (pending) cancelQuietly(pending.job.id);
    setPending(null);
    setStep({ kind: 'idle' });
  };

  return (
    <Card>
      <CardHeader
        title="New video"
        id="new-video-title"
        description="Upload a PDF, choose how it should be taught, and come back when it's rendered."
      />
      <form onSubmit={onSubmit} noValidate aria-labelledby="new-video-title" className="grid gap-6">
        <Dropzone
          id="pdf"
          file={file}
          maxMb={limits.maxPdfMb}
          error={fileError}
          disabled={locked}
          onFile={pick}
          onClear={() => {
            setFile(null);
            setFileError(null);
          }}
        />

        <div>
          <SegmentedControl
            name="mode"
            legend="Mode"
            value={options.mode}
            onChange={(mode) => setOptions((o) => withMode(o, mode))}
            disabled={locked}
            describedBy="mode-blurb"
            options={MODES.map((m) => ({
              value: m,
              label: MODE_LABELS[m],
              hint: `up to ${formatBudget(modeBudget(limits, m))}`,
            }))}
          />
          <p id="mode-blurb" className="mt-2 text-sm text-muted">
            {MODE_BLURBS[options.mode]}
          </p>
        </div>

        <SegmentedControl
          name="voice"
          legend="Narrator voice"
          value={options.voice}
          onChange={(voice) => set('voice', voice)}
          disabled={locked}
          options={VOICES.map((v) => ({ value: v, label: VOICE_LABELS[v] }))}
        />

        <div className="grid gap-5 rounded-xl border border-border bg-bg/60 p-4">
          <Switch
            id="presenter"
            label="On-camera presenter"
            description="A fictional lecturer introduces chapters."
            checked={options.presenter}
            onChange={(on) => set('presenter', on)}
            disabled={locked}
          />
          <div className="h-px bg-border" aria-hidden="true" />
          <Switch
            id="object-shots"
            label="3D object shots"
            description="Blender renders for physical craft such as drones; other topics stay 2D."
            checked={options.objectShots}
            onChange={(on) => set('objectShots', on)}
            disabled={locked}
          />
        </div>

        <div className="grid gap-5 sm:grid-cols-2">
          <Select
            id="audience"
            label="Audience"
            value={options.audience}
            onChange={(v) => set('audience', v as Audience)}
            disabled={locked}
            options={AUDIENCES.map((a) => ({ value: a, label: AUDIENCE_LABELS[a] }))}
          />
          <Select
            id="length"
            label="Length"
            value={lengthToValue(options.targetMinutes)}
            onChange={(v) => set('targetMinutes', valueToLength(options.mode, v))}
            disabled={locked}
            hint="Auto lets the lesson find its own length."
            options={lengthChoices(options.mode).map((c) => ({ value: lengthToValue(c.value), label: c.label }))}
          />
        </div>

        <div className="grid gap-4 border-t border-border pt-5">
          <p className="font-mono text-sm text-muted tabular-nums">
            Up to <span className="text-fg">{formatBudget(budget)}</span> of model usage · runs on the studio&apos;s renderer
          </p>
          {note ? (
            <p className="flex gap-2 text-sm text-muted">
              <Info aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-gold" />
              {note}
            </p>
          ) : null}

          {progress ? (
            <div className="grid gap-2">
              <div className="flex items-baseline justify-between gap-3 text-sm">
                <p aria-live="polite" className="text-fg">
                  {progress.live}
                </p>
                {progress.detail ? <span className="font-mono text-xs text-muted tabular-nums">{progress.detail}</span> : null}
              </div>
              <ProgressBar value={progress.value} label="Upload progress" />
            </div>
          ) : null}

          <div aria-live="assertive">
            {step.kind === 'error' ? (
              <div className="rounded-xl border border-red/40 bg-red/5 p-4">
                <p className="text-sm text-red">{step.message}</p>
                {step.canRetry && pending ? (
                  <div className="mt-3 flex flex-wrap gap-2">
                    <Button size="sm" onClick={retry}>
                      <RotateCcw aria-hidden="true" />
                      Try again
                    </Button>
                    <Button size="sm" variant="secondary" onClick={startOver}>
                      Start over
                    </Button>
                  </div>
                ) : null}
              </div>
            ) : null}
          </div>

          {pending && !busy ? null : (
            <Button type="submit" size="lg" disabled={busy} className="w-full sm:w-auto sm:justify-self-start">
              {busy ? 'Working…' : 'Create video'}
              {busy ? null : <ArrowRight aria-hidden="true" />}
            </Button>
          )}
        </div>
      </form>
    </Card>
  );
}
