// Browser-side calls to the studio API: JSON fetch with the `{error}` shape, and the XHR PUT
// that uploads the PDF straight to storage with real progress.

import type { getJobView, studioStatus } from '@/lib/jobs';
import type { Job } from '@/lib/types';
import { formatBytes } from './format';

/** GET /api/status */
export type StudioStatus = Awaited<ReturnType<typeof studioStatus>>;
/** GET /api/jobs/:id */
export type JobView = Awaited<ReturnType<typeof getJobView>>;
/** POST /api/jobs (201) */
export interface CreatedJob {
  job: Job;
  upload: { url: string; method: 'PUT'; headers: Record<string, string> };
}

export const OFFLINE_MESSAGE = "Couldn't reach the studio. Check your connection and try again.";

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
    this.name = 'ApiError';
  }
}

/** Fetch a same-origin JSON endpoint. Non-2xx → ApiError(status, server's sentence); no network → status 0. */
export async function apiJson<T>(path: string, init: { method?: string; json?: unknown } = {}): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path, {
      method: init.method ?? 'GET',
      headers: init.json === undefined ? { accept: 'application/json' } : { accept: 'application/json', 'content-type': 'application/json' },
      body: init.json === undefined ? undefined : JSON.stringify(init.json),
      cache: 'no-store',
    });
  } catch {
    throw new ApiError(0, OFFLINE_MESSAGE);
  }
  let data: unknown = null;
  try {
    data = await res.json();
  } catch {
    data = null;
  }
  if (!res.ok) {
    const error = typeof data === 'object' && data !== null ? (data as { error?: unknown }).error : undefined;
    throw new ApiError(res.status, typeof error === 'string' && error ? error : `The request failed (HTTP ${res.status}).`);
  }
  return data as T;
}

export function isAuthError(err: unknown): boolean {
  return err instanceof ApiError && err.status === 401;
}

export function errorMessage(err: unknown): string {
  if (err instanceof ApiError || err instanceof UploadError) return err.message;
  return 'Something went wrong. Try again.';
}

/**
 * The session expired or the code changed: sign in again, then come back here. A full page load
 * on purpose, so no client state from the old session survives.
 */
export function redirectToAccess(): void {
  const here = `${window.location.pathname}${window.location.search}`;
  // eslint-disable-next-line @next/next/no-location-assign-relative-destination
  window.location.assign(`/access?next=${encodeURIComponent(here)}`);
}

/** Why a file can't be submitted, or null when it's a PDF within the size limit. */
export function validatePdf(file: { name: string; type: string; size: number }, maxPdfMb: number): string | null {
  const isPdf = file.type === 'application/pdf' || /\.pdf$/i.test(file.name);
  if (!isPdf) return 'Choose a PDF file.';
  if (file.size <= 0) return 'This file is empty.';
  if (file.size > maxPdfMb * 1024 * 1024) return `This PDF is ${formatBytes(file.size)}; the limit is ${maxPdfMb} MB.`;
  return null;
}

/** status 0 = network/CORS failure, -1 = aborted, else the storage's HTTP status. */
export class UploadError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
    this.name = 'UploadError';
  }
}

function uploadFailure(status: number): UploadError {
  if (status === 403) return new UploadError(status, 'The upload link has expired.');
  if (status === 413) return new UploadError(status, 'The PDF is too large for this upload.');
  return new UploadError(status, `The upload failed (HTTP ${status}). Try again.`);
}

/**
 * PUT a file to a presigned URL with XMLHttpRequest (fetch has no upload progress). Sends every
 * header the API returned: the cloud store needs its x-vercel-blob-* and version headers too.
 */
export function putFile(
  url: string,
  headers: Record<string, string>,
  body: Blob,
  onProgress: (fraction: number) => void,
  signal?: AbortSignal,
): Promise<void> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('PUT', url);
    for (const [name, value] of Object.entries(headers)) xhr.setRequestHeader(name, value);
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable && e.total > 0) onProgress(Math.min(1, e.loaded / e.total));
    };
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        onProgress(1);
        resolve();
      } else {
        reject(uploadFailure(xhr.status));
      }
    };
    xhr.onerror = () => reject(new UploadError(0, 'The upload was interrupted. Check your connection and try again.'));
    xhr.onabort = () => reject(new UploadError(-1, 'The upload was stopped.'));
    if (signal) {
      if (signal.aborted) {
        reject(new UploadError(-1, 'The upload was stopped.'));
        return;
      }
      signal.addEventListener('abort', () => xhr.abort(), { once: true });
    }
    xhr.send(body);
  });
}
