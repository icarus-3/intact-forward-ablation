"""Fetch the three public files required by ACT/DP and check the original pinned hashes."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

base=Path(__file__).resolve().parent
tree=ast.parse((base/"p2/upstream.py").read_text())
pins=next(ast.literal_eval(x.value) for x in tree.body
          if isinstance(x,ast.Assign) and isinstance(x.targets[0],ast.Name) and x.targets[0].id=="PINS")
dest=base/"p2vendor"
dest.mkdir(exist_ok=True)
curl=["curl","-fsSL","--proto","=https","--proto-redir","=https","--retry","3"]

def check(path,expected):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise ValueError(f"Unexpected SHA-256 for {path}")

for name,digest in pins.items():
    target=dest/name
    if not target.exists():
        if name.endswith(".whl"):
            pkg,version=name.split("-")[:2]
            doc=json.loads(subprocess.check_output(curl+[f"https://pypi.org/pypi/{pkg}/{version}/json"]))
            url=next(x["url"] for x in doc["urls"] if x["filename"]==name and x["digests"]["sha256"]==digest)
        else:
            url="https://download.pytorch.org/models/"+name
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            path=Path(tmp)/name
            subprocess.run(curl+[url,"-o",str(path)],check=True)
            check(path,digest)
            path.rename(target)
    check(target,digest)
    print("Verified",name)
