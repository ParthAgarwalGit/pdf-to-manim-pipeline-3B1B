import { randomBytes } from 'node:crypto';

const ALPHABET = 'abcdefghijklmnopqrstuvwxyz234567'; // base32, 5 bits per char
const JOB_ID = /^j[a-z2-7]{20}$/;

/** 'j' + 20 base32 chars = 100 random bits. */
export function newJobId(): string {
  const bytes = randomBytes(20);
  let id = 'j';
  for (const b of bytes) id += ALPHABET[b & 31];
  return id;
}

/** Strict: every `:id` route answers 404 for anything else. */
export function isJobId(value: unknown): value is string {
  return typeof value === 'string' && JOB_ID.test(value);
}
