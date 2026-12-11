// The access page's pure helpers: where to go after signing in, and what each error means.

export const DEFAULT_NEXT = '/studio';

/**
 * Only same-site absolute paths: "/x" but not "//host", "/\host", or anything with whitespace,
 * control characters or backslashes (browsers strip tabs and newlines, which can turn
 * "/\t/host" into "//host").
 */
export function safeNextPath(next: string | string[] | null | undefined): string {
  if (typeof next !== 'string' || next.length > 2000) return DEFAULT_NEXT;
  if (!next.startsWith('/') || next.startsWith('//')) return DEFAULT_NEXT;
  if (/[\u0000- \u007f\\]/.test(next)) return DEFAULT_NEXT;
  return next;
}

/** POST /api/session failures, by status. */
export function accessErrorMessage(status: number): string {
  switch (status) {
    case 401:
      return "That code isn't right.";
    case 429:
      return 'Too many tries. Wait 15 minutes.';
    case 503:
      return "The studio isn't set up yet.";
    default:
      return 'Something went wrong. Try again.';
  }
}
