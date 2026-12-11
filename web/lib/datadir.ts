import path from 'node:path';

/** Root of the fs drivers' data: env DATA_DIR, else web/.data (gitignored). */
export function dataDir(): string {
  const env = process.env.DATA_DIR?.trim();
  return path.resolve(env ? env : path.join(/* turbopackIgnore: true */ process.cwd(), '.data'));
}
