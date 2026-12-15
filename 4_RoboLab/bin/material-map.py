"""Supply a referenced but missing normal map from the exact same pinned NVIDIA texture."""
import hashlib
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE / 'robolab_runtime/RoboLab/assets'
DEST = ROOT / 'objects/vomp/container_e05/textures/T_Plastic_Normal_1k.png'
SRC = ROOT / 'fixtures/textures/T_Plastic_Normal_1k.png'
EXPECTED = '017086a4fb5d697900eaa4f52a4918ad7d559405dc733e8af3b090efc5875300'
if DEST.exists():
    if hashlib.sha256(DEST.read_bytes()).hexdigest() != EXPECTED:
        raise ValueError('Existing normal map differs, leaving it unchanged')
elif SRC.is_file() and hashlib.sha256(SRC.read_bytes()).hexdigest() == EXPECTED:
    assert '../textures/T_Plastic_Normal_1k.png' in (DEST.parents[1]/'materials/Plastic_B.mdl').read_text()
    DEST.parent.mkdir(parents=True, exist_ok=True)
    with DEST.open('xb') as f:
        f.write(SRC.read_bytes())
    print('Resolved NVIDIA normal map at', DEST)
else:
    print('Waiting for LFS texture', SRC)
