// The file interface both drivers implement. File bytes never pass through a Function: callers
// get presigned URLs and talk to storage directly (the fs driver's dev-only route stands in for
// Blob locally).

import { isJobId } from '../ids';

export type FileName = 'input.pdf' | 'video.mp4' | 'poster.jpg';

export const CONTENT_TYPES: Record<FileName, string> = {
  'input.pdf': 'application/pdf',
  'video.mp4': 'video/mp4',
  'poster.jpg': 'image/jpeg',
};

export const MB = 1024 * 1024;
export const MAX_VIDEO_BYTES = 600 * MB;
export const MAX_POSTER_BYTES = 5 * MB;

export function blobPath(jobId: string, name: FileName): string {
  return `jobs/${jobId}/${name}`;
}

const BLOB_PATH = /^jobs\/(j[a-z2-7]{20})\/(input\.pdf|video\.mp4|poster\.jpg)$/;

/** Parse an allowed pathname (`jobs/<id>/(input.pdf|video.mp4|poster.jpg)`), else null. */
export function parseBlobPath(pathname: string): { jobId: string; name: FileName } | null {
  const m = BLOB_PATH.exec(pathname);
  if (!m || !isJobId(m[1])) return null;
  return { jobId: m[1], name: m[2] as FileName };
}

export interface PresignedPut {
  url: string;
  method: 'PUT';
  headers: Record<string, string>;
}

export interface PutConstraints {
  contentType: string;
  maxBytes: number;
  validForMs: number;
  /** False: the PUT fails when the file already exists (signed into the URL). */
  allowOverwrite: boolean;
}

export interface Files {
  readonly kind: 'fs' | 'blob';
  /** `base` is the site's public origin (used only by the fs driver for absolute URLs). */
  presignPut(pathname: string, c: PutConstraints, base: string): Promise<PresignedPut>;
  presignGet(pathname: string, validForMs: number, base: string): Promise<string>;
  /** Size of a stored file, or null when it does not exist. */
  head(pathname: string): Promise<{ size: number } | null>;
  del(pathnames: string[]): Promise<void>;
}
