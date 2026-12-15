const FNV_OFFSET = 0xcbf29ce484222325n;
const FNV_PRIME = 0x100000001b3n;
const MASK64 = 0xffffffffffffffffn;
const MASK32 = 0xffffffffn;
const encoder = new TextEncoder();

/** FNV-1a 64-bit over UTF-8 bytes, matching Python & Rust exporters bit-for-bit. */
export function fnv1a64(text: string): [number, number] {
  const bytes = encoder.encode(text);
  let h = FNV_OFFSET;
  for (let i = 0; i < bytes.length; i++) {
    h ^= BigInt(bytes[i]);
    h = (h * FNV_PRIME) & MASK64;
  }
  if (h === 0n) {
    h = 1n;
  }
  return [Number(h & MASK32), Number((h >> 32n) & MASK32)];
}
