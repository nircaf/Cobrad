"""Export MNE's built-in 'standard_1020' montage (as returned by make_standard_montage, i.e.
in its native MRI frame, metres) to rust_hep/assets/standard_1020.json.

Every float is stored twice: as a JSON number (readable) and as its IEEE-754 bit pattern
(u64, exact). The Rust side reads the bit patterns and reproduces MNE's transform_to_head
(get_ras_to_neuromag_trans from the nasion/LPA/RPA fiducials) itself.
"""
import json, os, struct, warnings
import numpy as np
import mne

warnings.simplefilter('ignore')
m = mne.channels.make_standard_montage('standard_1020')
from mne._fiff.constants import FIFF
fid = {}
eeg = []
for d in m.dig:
    if d['kind'] == FIFF.FIFFV_POINT_CARDINAL:
        fid[{1: 'lpa', 2: 'nasion', 3: 'rpa'}[int(d['ident'])]] = d['r']
    elif d['kind'] == FIFF.FIFFV_POINT_EEG:
        eeg.append(d['r'])
assert len(eeg) == len(m.ch_names)
frames = {int(d['coord_frame']) for d in m.dig}
assert frames == {FIFF.FIFFV_COORD_MRI}, frames


def bits(v):
    return [struct.unpack('<Q', struct.pack('<d', float(x)))[0] for x in v]


out = {
    'source': f'mne {mne.__version__} make_standard_montage("standard_1020")',
    'coord_frame': 'mri',
    'ch_names': list(m.ch_names),
    'ch_pos': [list(map(float, p)) for p in eeg],
    'ch_pos_bits': [bits(p) for p in eeg],
    'fiducials': {k: list(map(float, v)) for k, v in fid.items()},
    'fiducials_bits': {k: bits(v) for k, v in fid.items()},
}
# head-frame positions as MNE computes them (validation only, not read by Rust)
mh = mne.channels.montage.transform_to_head(m)
out['head_ch_pos_check'] = [list(map(float, d['r'])) for d in mh.dig if d['kind'] == FIFF.FIFFV_POINT_EEG]
path = os.path.join(os.path.dirname(__file__), '..', 'assets', 'standard_1020.json')
with open(path, 'w') as f:
    json.dump(out, f)
print('wrote', os.path.abspath(path), len(m.ch_names))
