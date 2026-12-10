// The job model shared by the site and the PC worker (docs/plans/web-studio.md, "Job model").

export type Mode = 'brief' | 'deep';
export type Voice = 'female' | 'male'; // CLI: --voice Sulafat | Charon
export type Audience = 'high-school' | 'undergraduate' | 'graduate';
export type JobStatus = 'uploading' | 'queued' | 'running' | 'done' | 'failed' | 'cancelled' | 'expired';
export type Phase =
  | 'queued'
  | 'starting'
  | 'reading'
  | 'planning'
  | 'writing'
  | 'voicing'
  | 'animating'
  | 'rendering'
  | 'presenter'
  | 'finishing'
  | 'uploading'
  | 'done';

export interface JobOptions {
  mode: Mode;
  voice: Voice;
  presenter: boolean; // on-camera presenter clips between scenes
  objectShots: boolean; // 3D object shots (Blender) for physical-craft scenes
  audience: Audience;
  targetMinutes: number | null; // allowlist: brief [null,3,5,8], deep [null,15,20,30]
}

export interface Job {
  id: string; // 'j' + 20 chars [a-z2-7], crypto-random (100 bits)
  title: string; // display only: PDF file name without .pdf, trimmed, max 120 chars
  createdAt: string; // ISO-8601 UTC
  pdfBytes: number;
  options: JobOptions;
  budgetUsd: number; // server-side: brief 4, deep 30 (env BRIEF_BUDGET_USD / DEEP_BUDGET_USD)
  status: JobStatus;
  phase: Phase;
  message: string | null; // one human-readable line for the current state
  scenesDone: number | null;
  scenesTotal: number | null;
  costUsd: number | null; // API spend so far (worker-reported)
  startedAt: string | null;
  finishedAt: string | null;
  cancelRequested: boolean;
  attempts: number; // times claimed
  video: { bytes: number; seconds: number; width: number; height: number; poster: boolean } | null;
  report: { runStatus: string; scenesTotal: number; scenesOk: number; message: string | null } | null;
  error: string | null;
  expiresAt: string | null; // set on done: finishedAt + VIDEO_RETENTION_DAYS
}

export interface WorkerState {
  state: 'idle' | 'busy' | 'paused-cap';
  jobId: string | null;
  spentTodayUsd: number; // settled spend today (IST day)
  committedTodayUsd: number; // settled + reserved budgets of unfinished jobs started today
  capUsd: number; // 60
  day: string; // 'YYYY-MM-DD' in Asia/Kolkata
  version: string;
  lastSeen: string; // set by the server when stored
}

/** What the worker sends: the server stamps lastSeen. */
export type WorkerReport = Omit<WorkerState, 'lastSeen'>;
