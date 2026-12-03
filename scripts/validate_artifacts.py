"""Offline integrity and PDF geometry checks; writes machine-readable receipt."""
from pathlib import Path
import json, re, unittest, io, hashlib, zipfile
import fitz
ROOT=Path(__file__).resolve().parents[1]

def main():
    suite=unittest.defaultTestLoader.discover(str(ROOT/'tests'))
    stream=io.StringIO();result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    assert result.wasSuccessful(),stream.getvalue()
    (ROOT/'results/test_log.txt').write_text(stream.getvalue(),encoding='utf-8')
    doc=fitz.open(ROOT/'WHITE_PAPER.pdf')
    geometry=[];texts=[]
    for i,p in enumerate(doc):
        texts.append(p.get_text())
        for block in p.get_text('dict')['blocks']:
            for line in block.get('lines',[]):
                for span in line['spans']:
                    x0,y0,x1,y1=span['bbox']
                    if x0 < 35 or x1 > 578 or y0 < 12 or y1 > 776:
                        geometry.append({'page':i+1,'text':span['text'],'bbox':span['bbox']})
    assert not geometry,geometry
    text='\n'.join(texts)
    for needle in ['Abstract','State reset','Exact scalar chunk','common','References','Diagnostic figures']:
        assert needle.lower() in text.lower(),needle
    patterns=[r'-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----',r'gh[pousr]_[A-Za-z0-9]{30,}',r'AKIA[0-9A-Z]{16}']
    hits=[]
    for p in ROOT.rglob('*'):
        if not p.is_file() or '__pycache__' in p.parts:continue
        if p.suffix in ['.md','.py','.txt','.json','.csv']:
            content=p.read_text(encoding='utf-8')
            for pattern in patterns:
                if re.search(pattern,content):hits.append(p.relative_to(ROOT).as_posix())
    assert not hits,hits
    original=ROOT/'history/Titans-Memory-Dynamics-Audit-v1.0.0.zip'
    original_hash=hashlib.sha256(original.read_bytes()).hexdigest()
    assert original_hash=='e1c4f1205fd2dfe00af4e6af5f8c2784a43d96247f92a47249fabf544d6301bd'
    with zipfile.ZipFile(original) as z:
        assert z.testzip() is None
        prefix='Titans-Memory-Dynamics-Audit/'
        for line in z.read(prefix+'SHA256SUMS.txt').decode().splitlines():
            digest,name=line.split('  ',1)
            assert hashlib.sha256(z.read(prefix+name)).hexdigest()==digest,name
        for name in ['tests/test_audit.py','src/dynamics.py']:
            assert z.read(prefix+name)==(ROOT/name).read_bytes(),name
    receipt={'audit_version':'1.1.0','tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),'pdf_pages':len(doc),'out_of_bounds_text_spans':geometry,'basic_secret_pattern_hits':hits,'pdf_sha256':hashlib.sha256((ROOT/'WHITE_PAPER.pdf').read_bytes()).hexdigest(),'original_archive_sha256':original_hash,'limits':'Pattern scan is not an exhaustive secret detector. PDF geometry check supplements visual inspection. Tests do not execute Titans.'}
    (ROOT/'results/validation.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(receipt,indent=2))

if __name__=='__main__':main()
