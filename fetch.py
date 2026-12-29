"""Download selected v1.0.0 archives, check SHA-256, and unpack into a clean clone."""
from pathlib import Path, PurePosixPath
import argparse
import hashlib
import shutil
import subprocess
import tarfile
import tempfile

BASE = Path(__file__).resolve().parent
URL = "https://github.com/icarus-3/intact-forward-ablation/releases/download/v1.0.0/"
HASHES = {line[66:]:line[:64] for line in (BASE/"downloads.sha256").read_text().splitlines()}
SOURCE = "P2-teacher-source.tar.gz"
GROUPS = {
    "demo": ["P1-core.tar.gz"],
    "push": ["P1-"+n+".tar.gz" for n in ("core","seeds","transfer")],
    "p1": [k for k in HASHES if k.startswith("P1-")],
    "train": ["P2-inputs.tar.gz","P2-baselines.tar.gz"],
    "scale": ["P2-inputs.tar.gz","P2-baselines.tar.gz","P2-S5.tar.gz","P2-reference.tar.gz"],
    "p2": [k for k in HASHES if k.startswith("P2-") and k.endswith(".tar.gz") and k!=SOURCE],
    "source": [SOURCE],
    "reports": [k for k in HASHES if k.endswith(".html")],
}

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(2**20),b""):
            h.update(b)
    return h.hexdigest()

def fetch(name,folder,offline):
    f=folder/name
    if not f.exists():
        if offline:
            raise FileNotFoundError(f)
        tmp=folder/(name+".part")
        subprocess.run(["curl","--proto","=https","--proto-redir","=https","-fL","--retry","4","-C","-","-o",str(tmp),URL+name],check=True)
        if digest(tmp)!=HASHES[name]:
            raise ValueError(f"Bad download. Inspect or delete {tmp} before retrying")
        tmp.rename(f)
    elif digest(f)!=HASHES[name]:
        raise ValueError(f"Hash mismatch for {f}")
    print("Verified",name,flush=True)
    return f

def unpack(path):
    with tarfile.open(path, "r|gz", bufsize=2**20) as archive:
        for item in archive:
            key=PurePosixPath(item.name)
            if (not item.isfile() or key.is_absolute() or ".." in key.parts or
                key.parts[0]!=path.name[:2] or "\\" in item.name):
                raise ValueError(item.name)
            dst=BASE/key
            if dst.resolve()!=dst:
                raise ValueError(f"Symlink in destination {dst}")
            dst.parent.mkdir(parents=True,exist_ok=True)
            with archive.extractfile(item) as reader, tempfile.NamedTemporaryFile(dir=dst.parent,delete=False) as out:
                shutil.copyfileobj(reader,out,2**20)
            temp=Path(out.name)
            try:
                if dst.exists():
                    if digest(temp)!=digest(dst):
                        raise ValueError(f"Refusing to overwrite {dst}. Use a clean clone.")
                else:
                    temp.rename(dst)
            finally:
                temp.unlink(missing_ok=True)
    print("Unpacked",path.name,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("groups",nargs="+",choices=tuple(GROUPS))
    p.add_argument("--cache",type=Path,default=BASE/"downloads")
    p.add_argument("--offline",action="store_true",help="Use pre-downloaded files only")
    a=p.parse_args()
    a.cache.mkdir(parents=True,exist_ok=True)
    for name in dict.fromkeys(n for g in a.groups for n in GROUPS[g]):
        file=fetch(name,a.cache,a.offline)
        if name.endswith(".tar.gz") and name!=SOURCE:
            unpack(file)
