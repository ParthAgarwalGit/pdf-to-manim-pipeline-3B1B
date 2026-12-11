'use client';

import { formatDate, formatDateTime } from '@/lib/client/format';
import { useHydrated } from '@/lib/client/hooks';

/** A date in the viewer's own time zone, rendered only in the browser (the server can't know it). */
export function LocalTime({ iso, dateOnly = false }: { iso: string | null; dateOnly?: boolean }) {
  const hydrated = useHydrated();
  if (!iso) return <span>—</span>;
  return (
    <time dateTime={iso} className="tabular-nums">
      {hydrated ? (dateOnly ? formatDate(iso) : formatDateTime(iso)) : ' '}
    </time>
  );
}
