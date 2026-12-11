// Plain-language renderer and queue status, from GET /api/status.

import type { Job } from '@/lib/types';
import type { StudioStatus } from './api';
import { formatBudget, formatUsd } from './format';

export type Tone = 'green' | 'blue' | 'gold' | 'faint';

export interface RendererSummary {
  label: string; // "Online · idle"
  detail: string | null; // extra context, e.g. "Daily budget used"
  tone: Tone;
  pulse: boolean;
}

export function rendererSummary(worker: StudioStatus['worker']): RendererSummary {
  switch (worker.state) {
    case 'idle':
      return { label: 'Online · idle', detail: null, tone: 'green', pulse: false };
    case 'busy':
      return { label: 'Online · rendering', detail: null, tone: 'blue', pulse: true };
    case 'paused-cap':
      return { label: 'Online · paused', detail: 'Daily budget used', tone: 'gold', pulse: false };
    default:
      return { label: 'Offline', detail: null, tone: 'faint', pulse: false };
  }
}

/** Dollars left today before the daily cap, never negative. */
export function remainingToday(budget: StudioStatus['budget']): number {
  return Math.max(0, budget.capUsd - budget.committedTodayUsd);
}

/** Why a queued job is (or isn't) about to start. */
export function queuedNote(status: StudioStatus, job: Pick<Job, 'budgetUsd'>): string {
  const { worker, budget } = status;
  if (worker.state === 'paused-cap') return "Today's budget is used up; this video starts after midnight IST.";
  if (worker.state === 'offline') return "The renderer is offline right now; your video will start when it's back.";
  const left = remainingToday(budget);
  if (left < job.budgetUsd) {
    return `Today's remaining budget (${formatUsd(left)}) is less than this video's ${formatBudget(job.budgetUsd)} cap, so it may wait until after midnight IST.`;
  }
  if (worker.state === 'busy') return 'The renderer is working on another video right now.';
  return 'The renderer is idle and checks for new work about once a minute.';
}

/** A heads-up shown in the form before submitting, or null when all is clear. */
export function submitNote(status: StudioStatus, budgetUsd: number): string | null {
  const { worker, budget, queue } = status;
  if (worker.state === 'offline') return "The renderer is offline right now. Your video will wait in the queue until it's back.";
  if (worker.state === 'paused-cap') return "Today's budget is used up; new videos start after midnight IST.";
  if (remainingToday(budget) < budgetUsd) {
    return `Less than ${formatBudget(budgetUsd)} of today's budget is left, so this video may wait until after midnight IST.`;
  }
  if (queue.length > 0) return `${queue.length} ${queue.length === 1 ? 'video is' : 'videos are'} waiting ahead of yours.`;
  return null;
}
