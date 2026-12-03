"""Create a deterministic ZIP of the checked release, excluding caches."""
from pathlib import Path
import hashlib, zipfile
from manifest import included
ROOT=Path(__file__).resolve().parents[1]

def main():
    target=ROOT.parent/'Titans-Memory-Dynamics-Audit-v1.1.0.zip'
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for p in sorted(ROOT.rglob('*')):
            if not included(p) and p.name!='SHA256SUMS.txt':continue
            info=zipfile.ZipInfo(ROOT.name+'/'+p.relative_to(ROOT).as_posix(),date_time=(2026,12,3,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=0o100644<<16
            z.writestr(info,p.read_bytes())
    with zipfile.ZipFile(target) as z:assert z.testzip() is None
    digest=hashlib.sha256(target.read_bytes()).hexdigest()
    target.with_suffix('.zip.sha256').write_text(digest+'  '+target.name+'\n',encoding='utf-8')
    print(str(target));print(digest)

if __name__=='__main__':main()
