const localApiOrigin = 'http://127.0.0.1:8000'

export function resolveApiOrigin(value: string | undefined, allowLocalDefault: boolean): string {
  const candidate = value?.trim()
  if (!candidate) {
    if (allowLocalDefault) return localApiOrigin
    throw new Error('Set VITE_API_BASE_URL to the API origin before building the frontend.')
  }

  const url = URL.canParse(candidate) ? new URL(candidate) : undefined
  if (!url || !/^https?:\/\/[^/@?#\\\s]+\/*$/i.test(candidate)) {
    throw new Error('VITE_API_BASE_URL must be an HTTP(S) origin without credentials, a path, a query, or a fragment.')
  }
  const loopback = ['localhost', '127.0.0.1', '[::1]'].includes(url.hostname)
  if (url.protocol !== 'https:' && !loopback) {
    throw new Error('VITE_API_BASE_URL must use HTTPS for a remote API.')
  }
  return url.origin
}
