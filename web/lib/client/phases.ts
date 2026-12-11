// Job status and phase display: the stepper's phase list, labels and one-line summaries.

import type { Job, JobStatus, Phase } from '@/lib/types';
import { formatClock } from './format';

/** Every phase in pipeline order (the worker reports them in this order). */
const PHASE_ORDER: readonly Phase[] = [
  'queued',
  'starting',
  'reading',
  'planning',
  'writing',
  'voicing',
  'animating',
  'rendering',
  'presenter',
  'finishing',
  'uploading',
  'done',
];

export const PHASE_LABELS: Record<Phase, string> = {
  queued: 'Queued',
  starting: 'Starting',
  reading: 'Reading',
  planning: 'Planning',
  writing: 'Writing',
  voicing: 'Voicing',
  animating: 'Animating',
  rendering: 'Rendering',
  presenter: 'Presenter',
  finishing: 'Finishing',
  uploading: 'Uploading',
  done: 'Done',
};

/** The stepper's phases for a running job; `presenter` only when the presenter option is on. */
export function phaseSteps(presenter: boolean): Phase[] {
  return PHASE_ORDER.filter((p) => p !== 'queued' && p !== 'done' && (presenter || p !== 'presenter'));
}

export type StepState = 'done' | 'current' | 'upcoming';

export interface PhaseStep {
  phase: Phase;
  label: string;
  state: StepState;
}

/** Each step as done / current / upcoming relative to the job's current phase. */
export function phaseStepStates(presenter: boolean, current: Phase): PhaseStep[] {
  const at = PHASE_ORDER.indexOf(current);
  return phaseSteps(presenter).map((phase) => {
    const i = PHASE_ORDER.indexOf(phase);
    const state: StepState = i < at ? 'done' : i === at ? 'current' : 'upcoming';
    return { phase, label: PHASE_LABELS[phase], state };
  });
}

export const STATUS_LABELS: Record<JobStatus, string> = {
  uploading: 'Uploading',
  queued: 'Queued',
  running: 'Running',
  done: 'Ready',
  failed: 'Failed',
  cancelled: 'Cancelled',
  expired: 'Expired',
};

const ACTIVE: readonly JobStatus[] = ['uploading', 'queued', 'running'];

/** Still changing: worth polling. */
export function isActive(status: JobStatus): boolean {
  return ACTIVE.includes(status);
}

/** One short line for a job card. */
export function jobSummary(job: Job): string {
  switch (job.status) {
    case 'uploading':
      return 'Waiting for the upload';
    case 'queued':
      return job.cancelRequested ? 'Cancelling' : 'Waiting in the queue';
    case 'running': {
      if (job.cancelRequested) return 'Cancelling';
      const scenes = job.scenesTotal ? ` · ${job.scenesDone ?? 0}/${job.scenesTotal} scenes` : '';
      return `${PHASE_LABELS[job.phase]}${scenes}`;
    }
    case 'done':
      return job.video ? `Ready to watch · ${formatClock(job.video.seconds)}` : 'Ready to watch';
    case 'failed':
      return 'The render failed';
    case 'cancelled':
      return 'Cancelled';
    case 'expired':
      return 'Video deleted';
  }
}
