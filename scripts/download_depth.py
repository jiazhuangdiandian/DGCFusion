"""Download the official Small checkpoint and verify its upstream LFS SHA256."""
import argparse
import hashlib
from pathlib import Path
import re
import urllib.request
import time

REPO = 'https://huggingface.co/depth-anything/Depth-Anything-V2-Small'
FILENAME = 'depth_anything_v2_vits.pth'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path,
                   default=Path(__file__).resolve().parents[1] / 'weights' / FILENAME)
    args = p.parse_args()
    with urllib.request.urlopen(f'{REPO}/raw/main/{FILENAME}', timeout=60) as r:
        pointer = r.read().decode('utf-8')
    match = re.search(r'oid sha256:([0-9a-f]{64})', pointer)
    size_match = re.search(r'^size (\d+)', pointer, re.M)
    if not match or not size_match:
        raise RuntimeError('Official LFS pointer could not be verified')
    expected, expected_size = match.group(1), int(size_match.group(1))
    if args.output.exists() and sha256(args.output) == expected:
        print('Already verified:', args.output)
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.download')
    print('Expected official SHA256:', expected, flush=True)
    print('Downloading official Small model...', flush=True)
    for attempt in range(4):
        try:
            url = f'{REPO}/resolve/main/{FILENAME}?download=true'
            with urllib.request.urlopen(url, timeout=120) as response:
                with temporary.open('wb') as out:
                    while block := response.read(1024 * 1024):
                        out.write(block)
            break
        except (OSError, urllib.error.URLError):
            if attempt == 3:
                raise
            print(f'Retrying download ({attempt+1}/3)...', flush=True)
            time.sleep(2)
    actual = sha256(temporary)
    if actual != expected or temporary.stat().st_size != expected_size:
        raise RuntimeError(f'Checkpoint verification failed: {actual}; retained {temporary}')
    temporary.replace(args.output)
    args.output.with_suffix('.sha256').write_text(expected + '  ' + args.output.name + '\n')
    print('Verified SHA256:', expected)
    print('Saved:', args.output)


if __name__ == '__main__':
    main()
