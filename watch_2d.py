"""Follow the local comparison workers' logs and the observations they write."""
import argparse
from datetime import datetime
import locale
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parent / 'runs' / 'comparison_v1'


def run_status(method):
    pairs = 0
    pending = []
    for rep in sorted(method.glob('rep_*')):
        modes_done = 0
        for mode in ('reference', 'nh'):
            folder = rep / mode
            if (folder / 'summary.json').is_file():
                modes_done += 1
                continue
            records = folder / 'g_calls.jsonl'
            label = 'g-call rows'
            if not records.is_file():
                records = next(rep.glob(f'tmp*/{mode}/evaluation.jsonl'), None)
                label = 'restored evaluation rows'
            if records is not None:
                try:
                    with records.open('rb') as stream:
                        count = sum(line.endswith(b'\n') for line in stream)
                except FileNotFoundError:
                    continue  # A completed import can rename its temporary directory.
                pending.append(f'{rep.name}/{mode}  {label}={count}')
        pairs += modes_done == 2
    return f'{pairs}/30 pairs' + ''.join(f' | {item}' for item in pending)


def read_log(path, offset):
    with path.open('rb') as stream:
        encoding = 'utf-16-le' if stream.read(2) == b'\xff\xfe' else 'utf-8'
        stream.seek(0, 2)
        start = offset if offset is not None and offset <= stream.tell() else 0
        stream.seek(start)
        data = stream.read()
    newline = '\n'.encode(encoding)
    end = data.rfind(newline)
    if end < 0:
        return start, []
    length = end + len(newline)
    try:
        message = data[:length].decode(encoding)
    except UnicodeDecodeError:
        message = data[:length].decode(locale.getencoding(), errors='replace')
    lines = message.lstrip('\ufeff').splitlines()
    return start + length, lines[-1:] if offset is None else lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--once', action='store_true', help='Print one snapshot and exit')
    args = parser.parse_args()
    statuses, offsets = {}, {}
    while True:
        for method in sorted((ROOT / 'rastrigin2d').glob('*/')):
            status = run_status(method)
            stamp = datetime.now().strftime('%H:%M:%S')
            if statuses.get(method) != status:
                print(f'[{stamp}] {method.name:<19} {status}', flush=True)
                statuses[method] = status
            logs = [ROOT / 'logs' / (method.name + ext) for ext in ('.out', '.err')]
            if method.name == 'AK-MCS-EFF':
                logs.append(ROOT / 'logs' / 'rastrigin_eff_resume.log')
            for log in logs:
                if log.is_file():
                    initial = log not in offsets
                    offsets[log], lines = read_log(log, offsets.get(log))
                    for line in lines:
                        label = 'last saved' if initial else 'new'
                        print(f'  [{label} | {log.name}] {line}', flush=True)
        if args.once:
            return
        time.sleep(5)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
