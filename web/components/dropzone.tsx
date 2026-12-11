'use client';

import { FileText, FileUp } from 'lucide-react';
import { type DragEvent, useRef, useState } from 'react';
import { formatBytes } from '@/lib/client/format';

/** Drop a PDF here or click to pick one. Validation is the parent's job (it gets the raw File). */
export function Dropzone({
  id,
  file,
  maxMb,
  error,
  disabled = false,
  onFile,
  onClear,
}: {
  id: string;
  file: File | null;
  maxMb: number;
  error: string | null;
  disabled?: boolean;
  onFile: (file: File) => void;
  onClear: () => void;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  const errorId = `${id}-error`;
  const hintId = `${id}-hint`;

  const open = () => inputRef.current?.click();
  const onDragOver = (e: DragEvent) => {
    e.preventDefault();
    if (disabled) return;
    e.dataTransfer.dropEffect = 'copy';
    setOver(true);
  };
  const onDragLeave = (e: DragEvent) => {
    if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setOver(false);
  };
  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setOver(false);
    if (disabled) return;
    const dropped = e.dataTransfer.files?.[0];
    if (dropped) onFile(dropped);
  };

  return (
    <div>
      <label htmlFor={id} className="mb-2 block text-sm font-medium text-fg">
        PDF
      </label>
      <div
        onDragEnter={onDragOver}
        onDragOver={onDragOver}
        onDragLeave={onDragLeave}
        onDrop={onDrop}
        className={`rounded-xl border border-dashed transition-colors ${
          over ? 'border-blue bg-blue/5' : error ? 'border-red/60 bg-bg' : 'border-border-strong bg-bg hover:border-muted/60'
        } ${disabled ? 'opacity-60' : ''}`}
      >
        <input
          ref={inputRef}
          id={id}
          type="file"
          accept="application/pdf,.pdf"
          className="sr-only"
          tabIndex={-1}
          disabled={disabled}
          aria-describedby={`${hintId}${error ? ` ${errorId}` : ''}`}
          onChange={(e) => {
            const picked = e.target.files?.[0];
            if (picked) onFile(picked);
            e.target.value = ''; // so picking the same file again still fires change
          }}
        />
        {file ? (
          <div className="flex flex-wrap items-center gap-3 p-4">
            <span className="grid size-10 shrink-0 place-items-center rounded-lg border border-border bg-surface-2 text-blue">
              <FileText aria-hidden="true" className="size-5" />
            </span>
            <div className="min-w-0 flex-1">
              <p className="truncate text-sm font-medium text-fg" title={file.name}>
                {file.name}
              </p>
              <p id={hintId} className="font-mono text-xs text-muted tabular-nums">
                {formatBytes(file.size)} · limit {maxMb} MB
              </p>
            </div>
            <div className="flex gap-1">
              <button
                type="button"
                onClick={open}
                disabled={disabled}
                className="rounded-md px-2.5 py-1.5 text-sm text-muted hover:bg-surface-2 hover:text-fg disabled:pointer-events-none"
              >
                Change
              </button>
              <button
                type="button"
                onClick={onClear}
                disabled={disabled}
                className="rounded-md px-2.5 py-1.5 text-sm text-muted hover:bg-surface-2 hover:text-fg disabled:pointer-events-none"
              >
                Remove
              </button>
            </div>
          </div>
        ) : (
          <button
            type="button"
            onClick={open}
            disabled={disabled}
            className="flex w-full flex-col items-center gap-2 rounded-xl px-4 py-10 text-center disabled:pointer-events-none"
          >
            <span className="grid size-11 place-items-center rounded-full border border-border bg-surface-2 text-blue">
              <FileUp aria-hidden="true" className="size-5" />
            </span>
            <span className="text-sm text-fg">
              Drop a PDF here, or <span className="font-medium text-blue underline-offset-4 hover:underline">choose a file</span>
            </span>
            <span id={hintId} className="font-mono text-xs text-muted">
              PDF up to {maxMb} MB
            </span>
          </button>
        )}
      </div>
      {error ? (
        <p id={errorId} role="alert" className="mt-2 text-sm text-red">
          {error}
        </p>
      ) : null}
    </div>
  );
}
