import argparse
from pathlib import Path
import subprocess
import sys

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['prepare', 'train', 'test', 'smoke', 'download'])
    args, rest = p.parse_known_args()
    scripts = dict(prepare='scripts/prepare_depth.py', train='train.py', test='test.py',
                   smoke='smoke_test.py', download='scripts/download_depth.py')
    raise SystemExit(subprocess.call([sys.executable, str(Path(__file__).parent / scripts[args.mode]), *rest]))
