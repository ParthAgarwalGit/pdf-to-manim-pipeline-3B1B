// blob driver: a private Vercel Blob store. Presigned URLs come from a per-pathname signed
// token (issueSignedToken) and presignUrl. Never calls list().

import {
  BlobNotFoundError,
  del,
  head,
  issueSignedToken,
  parseStoreIdFromDelegationToken,
  presignUrl,
} from '@vercel/blob';
import type { Files, PresignedPut, PutConstraints } from './types';

// The request headers @vercel/blob's own put() sends with a presigned PUT (SDK 2.9 uses API
// version 13). The browser and the worker send every header we return.
const BLOB_API_VERSION = '13';

export class BlobFiles implements Files {
  readonly kind = 'blob' as const;

  async presignPut(pathname: string, c: PutConstraints): Promise<PresignedPut> {
    const validUntil = Date.now() + c.validForMs;
    const allowedContentTypes = [c.contentType];
    const maximumSizeInBytes = Math.floor(c.maxBytes);
    const token = await issueSignedToken({
      pathname,
      operations: ['put'],
      validUntil,
      allowedContentTypes,
      maximumSizeInBytes,
    });
    // Every upload option is passed explicitly so it is part of the URL's signature; the SDK's
    // defaults could otherwise change under us.
    const { presignedUrl } = await presignUrl(token, {
      operation: 'put',
      pathname,
      validUntil,
      allowedContentTypes,
      maximumSizeInBytes,
      allowOverwrite: c.allowOverwrite,
      addRandomSuffix: false,
      access: 'private',
    });
    return {
      url: presignedUrl,
      method: 'PUT',
      headers: {
        'content-type': c.contentType,
        'x-content-type': c.contentType,
        'x-vercel-blob-access': 'private',
        'x-api-version': process.env.VERCEL_BLOB_API_VERSION_OVERRIDE || BLOB_API_VERSION,
        'x-vercel-blob-store-id': parseStoreIdFromDelegationToken(token.delegationToken),
      },
    };
  }

  async presignGet(pathname: string, validForMs: number): Promise<string> {
    const validUntil = Date.now() + validForMs;
    const token = await issueSignedToken({ pathname, operations: ['get'], validUntil });
    const { presignedUrl } = await presignUrl(token, { operation: 'get', pathname, validUntil, access: 'private' });
    return presignedUrl;
  }

  async head(pathname: string): Promise<{ size: number } | null> {
    try {
      const meta = await head(pathname);
      return { size: meta.size };
    } catch (err) {
      if (err instanceof BlobNotFoundError) return null;
      throw err;
    }
  }

  async del(pathnames: string[]): Promise<void> {
    if (pathnames.length > 0) await del(pathnames);
  }
}
