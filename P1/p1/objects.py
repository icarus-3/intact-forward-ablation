"""Extract only two RoboTwin model directories from the pinned ZIP via HTTP ranges.
Every extracted member is checked against the CRC32 in the central directory.
"""
import tempfile
from pathlib import Path
import subprocess
from concurrent.futures import ThreadPoolExecutor
import zipfile
from assets import REV,BASE,FILES,extract,sha

def main():
    size=FILES["objects.zip"][0]
    start=3736521413  # central directory of the pinned archive
    url=f"{BASE}/resolve/{REV}/objects.zip"
    with tempfile.TemporaryDirectory() as directory:
        path=Path(directory)/"objects.zip"
        def get(pair):
            a,b=pair
            part=path.with_suffix(f".{a}")
            code=subprocess.check_output(["curl","-fsSL","--retry","4","--connect-timeout","18","--max-time","150","-r",f"{a}-{b-1}","-o",str(part),"-w","%{http_code}",url+f"?download=true&offset={a}"])
            assert code==b"206" and part.stat().st_size==b-a
            with path.open('r+b') as f:
                f.seek(a)
                f.write(part.read_bytes())
            print(a,b,sha(part),flush=True)
        path.touch()
        get((start,size))
        with zipfile.ZipFile(path) as z:
            ranges=[]
            for d in ('001_bottle','102_roller'):
                files=[i for i in z.infolist() if i.filename.startswith('objects/'+d+'/')]
                a=min(i.header_offset for i in files)
                b=max(i._end_offset for i in files)
                step=8<<20
                ranges.extend((i,min(i+step,b)) for i in range(a,b,step))
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(get,ranges))
        extract("objects.zip",path)
        with zipfile.ZipFile(path) as z:
            for i in z.infolist():
                if i.filename.startswith(("objects/001_bottle/","objects/102_roller/")) and not i.is_dir():
                    assert z.read(i)==(Path('RoboTwin/assets')/i.filename).read_bytes()
        print("Member CRCs verified.")
if __name__=="__main__":
    main()
