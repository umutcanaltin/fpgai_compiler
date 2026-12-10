"""Pure comparison of original vs independently regenerated paper reports."""
import json
from hashlib import sha256
from pathlib import Path

FIGURES={".svg",".pdf",".png"}
TABLES={".csv",".json"}


def file_sha(path):
    digest=sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):digest.update(chunk)
    return digest.hexdigest()


def inventory(root):
    root=Path(root)
    if root.is_symlink() or not root.is_dir():raise ValueError("Missing or unsafe report directory")
    result={}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():raise ValueError("Symlink in report inventory")
        if path.is_dir():continue
        if not path.is_file() or path.suffix not in FIGURES|TABLES:
            raise ValueError("Unexpected report artifact: "+str(path))
        result[str(path.relative_to(root))]=path
    if not result:raise ValueError("Empty report inventory")
    return result


def _strict_json(path):
    def pairs(items):
        result={}
        for key,value in items:
            if key in result:raise ValueError("Duplicate JSON key: "+key)
            result[key]=value
        return result
    def invalid(value):
        raise ValueError("Nonfinite JSON constant: "+value)
    return json.loads(path.read_text(encoding="utf-8"),object_pairs_hook=pairs,parse_constant=invalid)


def _same_json(a,b):
    # Python equality conflates True/1 and False/0; preserve JSON types.
    return json.dumps(a,sort_keys=True,allow_nan=False)==json.dumps(b,sort_keys=True,allow_nan=False)


def normalized_publication_manifest(value,files):
    """Check all manifest hashes, then exclude only nondeterministic figure bytes."""
    hashes=value["files_sha256"]
    expected={name:file_sha(path) for name,path in files.items() if name!="publication_manifest.json"}
    if hashes!=expected:raise ValueError("Publication manifest does not bind report inventory")
    return {**value,"files_sha256":{name:d for name,d in hashes.items() if Path(name).suffix not in FIGURES}}


def compare_reports(original,regenerated):
    original=inventory(original);regenerated=inventory(regenerated)
    if set(original)!=set(regenerated):raise ValueError("Regenerated report file inventory differs")
    compared=[];figures=[]
    for name in sorted(original):
        a,b=original[name],regenerated[name]
        if a.suffix in FIGURES:
            if min(a.stat().st_size,b.stat().st_size)<=0:raise ValueError("Empty publication figure")
            figures.append(name);continue
        if name=="publication_manifest.json":
            x=normalized_publication_manifest(_strict_json(a),original)
            y=normalized_publication_manifest(_strict_json(b),regenerated)
            if not _same_json(x,y):raise ValueError("Regenerated publication manifest differs")
        elif a.suffix==".json":
            if not _same_json(_strict_json(a),_strict_json(b)):raise ValueError("Regenerated JSON differs: "+name)
        elif file_sha(a)!=file_sha(b):raise ValueError("Regenerated CSV differs: "+name)
        compared.append(name)
    if not compared:raise ValueError("No numerical or structured paper data compared")
    return {"compared_tables_and_json":compared,"figure_inventory_and_nonempty_checked":figures,
            "figure_bytes_not_compared":True}


def verify_summary(original,regenerated,*,publication=False):
    """Publication manifest contains fresh figure metadata hashes; compare others."""
    if publication:
        def clean(value):
            return {**value,"files_sha256":{k:v for k,v in value["files_sha256"].items() if Path(k).suffix not in FIGURES}}
        original,regenerated=clean(original),clean(regenerated)
    if not _same_json(original,regenerated):raise ValueError("Regenerated stage result differs")
