// An in-process mutex. Instances live on globalThis so every route bundle in one Node process
// (Next may load lib modules once per route) shares the same lock for the same name.

type Lock = { tail: Promise<void> };

const g = globalThis as typeof globalThis & { __studioLocks?: Map<string, Lock> };

export async function withLock<T>(name: string, fn: () => Promise<T>): Promise<T> {
  const locks = (g.__studioLocks ??= new Map());
  let lock = locks.get(name);
  if (!lock) {
    lock = { tail: Promise.resolve() };
    locks.set(name, lock);
  }
  const prev = lock.tail;
  let release!: () => void;
  lock.tail = new Promise<void>((resolve) => (release = resolve));
  await prev;
  try {
    return await fn();
  } finally {
    release();
  }
}
