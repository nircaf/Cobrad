"""Export the ICLabel network weights shipped with mne_icalabel (ICLabelNet.onnx, the backend
mne_icalabel uses when torch is absent) into rust_hep/assets/iclabel/.

Writes
  iclabel_net.json     graph description: initializers (name, shape, byte offset into the blob)
                       and the node list (op_type, inputs, outputs, attributes)
  iclabel_net.bin.gz   all initializers as little-endian float32 (gzip), concatenated

The ONNX protobuf is decoded with a small built-in reader, so neither `onnx` nor `torch` is needed.

Usage: python export_iclabel_weights.py [OUT_DIR]
"""
import gzip, json, os, struct, sys
from importlib.resources import files

import numpy as np


def varint(b, i):
    r = s = 0
    while True:
        c = b[i]
        i += 1
        r |= (c & 0x7F) << s
        s += 7
        if c < 0x80:
            return r, i


def fields(b):
    """Yield (field_number, wire_type, value) of one protobuf message."""
    i = 0
    while i < len(b):
        key, i = varint(b, i)
        fn, wt = key >> 3, key & 7
        if wt == 0:
            v, i = varint(b, i)
        elif wt == 1:
            v = b[i:i + 8]
            i += 8
        elif wt == 2:
            n, i = varint(b, i)
            v = b[i:i + n]
            i += n
        elif wt == 5:
            v = b[i:i + 4]
            i += 4
        else:
            raise ValueError(f'wire type {wt}')
        yield fn, wt, v


def packed_varints(v):
    out, i = [], 0
    while i < len(v):
        x, i = varint(v, i)
        out.append(x)
    return out


def signed(x):
    return x - (1 << 64) if x >= 1 << 63 else x


def tensor(b):
    t = {'dims': [], 'name': None, 'raw': None, 'float_data': [], 'data_type': None}
    for fn, wt, v in fields(b):
        if fn == 1:
            t['dims'] += [signed(x) for x in (packed_varints(v) if wt == 2 else [v])]
        elif fn == 2:
            t['data_type'] = v
        elif fn == 4:
            t['float_data'] += list(struct.unpack(f'<{len(v) // 4}f', v)) if wt == 2 else [struct.unpack('<f', v)[0]]
        elif fn == 7:
            t.setdefault('int64_data', [])
            t['int64_data'] += [signed(x) for x in (packed_varints(v) if wt == 2 else [v])]
        elif fn == 8:
            t['name'] = v.decode()
        elif fn == 9:
            t['raw'] = bytes(v)
    return t


def tensor_array(t):
    if t['data_type'] == 1:  # FLOAT
        arr = np.frombuffer(t['raw'], '<f4') if t['raw'] is not None else np.array(t['float_data'], '<f4')
    elif t['data_type'] == 7:  # INT64
        arr = np.frombuffer(t['raw'], '<i8') if t['raw'] is not None else np.array(t.get('int64_data', []), '<i8')
    else:
        raise ValueError(f"unsupported tensor type {t['data_type']} for {t['name']}")
    return arr.reshape(t['dims']) if t['dims'] else arr.reshape(())


def attribute(b):
    a = {'ints': [], 'floats': []}
    for fn, wt, v in fields(b):
        if fn == 1:
            a['name'] = v.decode()
        elif fn == 2:
            a['f'] = struct.unpack('<f', v)[0]
        elif fn == 3:
            a['i'] = signed(v)
        elif fn == 4:
            a['s'] = v.decode()
        elif fn == 5:
            a['t'] = tensor_array(tensor(v)).tolist()
        elif fn == 7:
            a['floats'] += list(struct.unpack(f'<{len(v) // 4}f', v)) if wt == 2 else [struct.unpack('<f', v)[0]]
        elif fn == 8:
            a['ints'] += [signed(x) for x in (packed_varints(v) if wt == 2 else [v])]
    name = a.pop('name')
    for k in ('i', 'f', 's', 't'):
        if k in a:
            return name, a[k]
    return name, a['ints'] if a['ints'] else a['floats']


def node(b):
    n = {'inputs': [], 'outputs': [], 'attrs': {}}
    for fn, wt, v in fields(b):
        if fn == 1:
            n['inputs'].append(v.decode())
        elif fn == 2:
            n['outputs'].append(v.decode())
        elif fn == 3:
            n['name'] = v.decode()
        elif fn == 4:
            n['op_type'] = v.decode()
        elif fn == 5:
            k, val = attribute(v)
            n['attrs'][k] = val
    return n


def value_info_name(b):
    for fn, wt, v in fields(b):
        if fn == 1:
            return v.decode()


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..', 'assets', 'iclabel')
    os.makedirs(out_dir, exist_ok=True)
    path = files('mne_icalabel.iclabel.network') / 'assets' / 'ICLabelNet.onnx'
    model = open(path, 'rb').read()
    graph = next(v for fn, wt, v in fields(model) if fn == 7)
    inits, nodes, inputs, outputs = [], [], [], []
    for fn, wt, v in fields(graph):
        if fn == 1:
            nodes.append(node(v))
        elif fn == 5:
            inits.append(tensor(v))
        elif fn == 11:
            inputs.append(value_info_name(v))
        elif fn == 12:
            outputs.append(value_info_name(v))
    blob = bytearray()
    index = []
    for t in inits:
        arr = tensor_array(t)
        entry = {'name': t['name'], 'shape': list(arr.shape), 'dtype': str(arr.dtype)}
        if arr.dtype == np.float32:
            entry['offset'] = len(blob)
            blob += arr.astype('<f4').tobytes()
        else:  # small int64 constants (reshape targets etc.) inline
            entry['value'] = arr.tolist()
        index.append(entry)
    meta = {'source': str(path), 'inputs': inputs, 'outputs': outputs, 'initializers': index, 'nodes': nodes}
    with open(os.path.join(out_dir, 'iclabel_net.json'), 'w') as f:
        json.dump(meta, f, indent=1)
    with open(os.path.join(out_dir, 'iclabel_net.bin.gz'), 'wb') as raw_f:
        with gzip.GzipFile(fileobj=raw_f, mode='wb', compresslevel=9, mtime=0) as f:
            f.write(bytes(blob))
    print(f'{len(index)} initializers ({len(blob)} bytes), {len(nodes)} nodes -> {out_dir}')


if __name__ == '__main__':
    main()
