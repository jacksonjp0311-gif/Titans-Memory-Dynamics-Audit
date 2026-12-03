from pathlib import Path
import hashlib, sys
ROOT=Path(__file__).resolve().parents[1]

def included(p):
    return p.is_file() and not any(x in p.parts for x in ['__pycache__','.git']) and p.name!='SHA256SUMS.txt'

def main():
    target=ROOT/'SHA256SUMS.txt'
    if '--check' in sys.argv:
        entries=target.read_text(encoding='utf-8').splitlines()
        for line in entries:
            digest,name=line.split('  ',1)
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
        expected={line.split('  ',1)[1] for line in entries}
        actual={p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if included(p)}
        assert actual==expected, (actual-expected,expected-actual)
        print(f'PASS: {len(entries)} artifact hashes and complete file coverage')
    else:
        entries=[f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT).as_posix()}' for p in sorted(ROOT.rglob('*')) if included(p)]
        target.write_text('\n'.join(entries)+'\n',encoding='utf-8')

if __name__=='__main__':main()
