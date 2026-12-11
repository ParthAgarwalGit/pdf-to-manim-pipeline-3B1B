// The Blob driver's presigned PUTs, with @vercel/blob mocked (no network).

import { beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('@vercel/blob', () => ({
  BlobNotFoundError: class BlobNotFoundError extends Error {},
  del: vi.fn(),
  head: vi.fn(),
  issueSignedToken: vi.fn(async () => ({ delegationToken: 'dt', clientSigningToken: 'cst', validUntil: 0 })),
  parseStoreIdFromDelegationToken: vi.fn(() => 'store_1'),
  presignUrl: vi.fn(async () => ({ presignedUrl: 'https://blob.example/put?sig=x' })),
}));

import { presignUrl } from '@vercel/blob';
import { BlobFiles } from '@/lib/files/blob';
import { blobPath } from '@/lib/files/types';

const JOB = 'j' + 'a'.repeat(20);

beforeEach(() => {
  vi.mocked(presignUrl).mockClear();
});

describe('7. blob driver', () => {
  it('signs addRandomSuffix:false into every presigned PUT', async () => {
    const files = new BlobFiles();
    const c = { contentType: 'video/mp4', maxBytes: 10, validForMs: 1000, allowOverwrite: true };
    const put = await files.presignPut(blobPath(JOB, 'video.mp4'), c);
    expect(put.url).toBe('https://blob.example/put?sig=x');
    expect(vi.mocked(presignUrl)).toHaveBeenCalledTimes(1);
    expect(vi.mocked(presignUrl).mock.calls[0][1]).toMatchObject({
      operation: 'put',
      pathname: `jobs/${JOB}/video.mp4`,
      addRandomSuffix: false,
      allowOverwrite: true,
      access: 'private',
    });
  });

  it('passes allowOverwrite through, so an input.pdf URL cannot replace an uploaded PDF', async () => {
    const c = { contentType: 'application/pdf', maxBytes: 10, validForMs: 1000, allowOverwrite: false };
    await new BlobFiles().presignPut(blobPath(JOB, 'input.pdf'), c);
    expect(vi.mocked(presignUrl).mock.calls[0][1]).toMatchObject({ allowOverwrite: false, addRandomSuffix: false });
  });
});
