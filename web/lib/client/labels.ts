// Human labels for job options, shared by the form, the cards and the job page.

import { TARGET_MINUTES } from '@/lib/options';
import type { Audience, JobOptions, Mode, Voice } from '@/lib/types';
import { formatTargetMinutes } from './format';

export const MODE_LABELS: Record<Mode, string> = {
  brief: 'Concept visualizer',
  deep: 'In-depth lecture',
};

export const MODE_BLURBS: Record<Mode, string> = {
  brief: 'A focused 3–8 minute video on the main ideas. Typically about an hour to render.',
  deep: 'A 15–25 minute lecture that walks through the whole document. Several hours to render, often overnight.',
};

export const VOICE_LABELS: Record<Voice, string> = {
  female: 'Female (Sulafat)',
  male: 'Male (Charon)',
};

export const AUDIENCE_LABELS: Record<Audience, string> = {
  'high-school': 'High school',
  undergraduate: 'Undergraduate',
  graduate: 'Graduate',
};

/** The length choices for a mode, "Auto" first. */
export function lengthChoices(mode: Mode): { value: number | null; label: string }[] {
  return TARGET_MINUTES[mode].map((value) => ({ value, label: formatTargetMinutes(value) }));
}

/** Short chips describing a job's options, in a fixed order. */
export function optionChips(o: JobOptions): string[] {
  return [
    MODE_LABELS[o.mode],
    `${o.voice === 'female' ? 'Female' : 'Male'} voice`,
    o.presenter ? 'Presenter on' : 'No presenter',
    o.objectShots ? '3D shots on' : '2D only',
    AUDIENCE_LABELS[o.audience],
    o.targetMinutes === null ? 'Auto length' : `${o.targetMinutes} min`,
  ];
}
