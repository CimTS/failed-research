"""RC01 encoder and independently seekable record reader. Fields use network bit order."""
import struct


def mapped(previous, current):
    error = current - previous
    bound = min(previous, 15 - previous)
    if abs(error) > bound:
        return bound + abs(error)
    return 2 * error if error >= 0 else -2 * error - 1


def original(previous, u):
    bound = min(previous, 15 - previous)
    if u > 2 * bound:
        excess = u - bound
        return previous + excess if previous < 8 else previous - excess
    return previous - (u + 1) // 2 if u % 2 else previous + u // 2


def encode_group(samples):
    residuals = [mapped(p, x) for p, x in zip(samples, samples[1:])]
    raw = '11' + ''.join(f'{x:04b}' for x in samples)
    best = raw
    for k in range(3):
        unary = ''.join('0' * (u >> k) + '1' for u in residuals)
        tail = ''.join(format(u % (1 << k), f'0{k}b') for u in residuals) if k else ''
        code = f'{k:02b}{samples[0]:04b}' + unary + tail
        if len(code) < len(best):
            best = code
    return best


def encode_record(block):
    groups = []
    for start in range(16, 144, 32):
        chunk = block[start:start + 32]
        for shift in (0, 4):
            groups.append(encode_group([(b >> shift) & 15 for b in chunk]))
    bits = ''.join(groups)
    padded = bits.ljust((len(bits) + 7) // 8 * 8, '0')
    return block[:16] + int(padded, 2).to_bytes(len(padded) // 8, 'big')


def write_file(path, blocks):
    # Reserve the index in the same file, then fill it with actual record offsets.
    n = len(blocks) // 144
    assert n and len(blocks) == n * 144
    offsets = [0]
    with path.open('xb') as out:
        out.write(struct.pack('<4sI', b'RC01', n))
        out.write(bytes(4 * (n + 1)))
        start = out.tell()
        for i in range(n):
            out.write(encode_record(blocks[144*i:144*(i+1)]))
            offsets.append(out.tell() - start)
        if offsets[-1] > 0xffffffff:
            raise ValueError('offset overflow')
        out.seek(8)
        out.write(struct.pack(f'<{n+1}I', *offsets))


def file_index(raw):
    if len(raw) < 12 or raw[:4] != b'RC01':
        raise ValueError('invalid header')
    n, = struct.unpack_from('<I', raw, 4)
    base = 8 + 4 * (n + 1)
    if not n or base > len(raw):
        raise ValueError('invalid index extent')
    offsets = struct.unpack_from(f'<{n+1}I', raw, 8)
    if offsets[0] or offsets[-1] != len(raw) - base:
        raise ValueError('invalid record region')
    if any(not 16 < b-a <= 146 for a,b in zip(offsets, offsets[1:])):
        raise ValueError('invalid record extent')
    return [base + off for off in offsets]


def decode(record):
    if not 16 < len(record) <= 146:
        raise ValueError('invalid record extent')
    bits = ''.join(f'{v:08b}' for v in record[16:])
    pos = 0

    def take(n):
        nonlocal pos
        if pos + n > len(bits):
            raise ValueError('truncated bit field')
        value = int(bits[pos:pos+n], 2) if n else 0
        pos += n
        return value

    out = bytearray(record[:16])
    tags = []
    for chunk in range(4):
        planes = []
        for plane in range(2):
            tag = take(2)
            tags.append(tag)
            if tag == 3:
                planes.append([take(4) for i in range(32)])
                continue
            group = [take(4)]
            high = []
            for i in range(31):
                quotient = 0
                while take(1) == 0:
                    quotient += 1
                    if quotient > (15 >> tag):
                        raise ValueError('residual exceeds nibble range')
                high.append(quotient << tag)
            for h in high:
                group.append(original(group[-1], h | take(tag)))
            planes.append(group)
        out.extend(lo | hi << 4 for lo, hi in zip(*planes))
    padding = len(bits) - pos
    if padding >= 8 or take(padding):
        raise ValueError('unexpected trailing data')
    return bytes(out), tags, padding
