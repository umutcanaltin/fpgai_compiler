"""Bounded original-stage result reading and create-only receipt publication."""
import json
from math import isfinite
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

MAX_RESULT_BYTES=128*1024*1024


def strict_decoder():
    """Reject duplicate keys and nonfinite numeric values, including overflow."""
    def pairs(items):
        result={}
        for key,value in items:
            if key in result:raise ValueError("Duplicate JSON key: "+key)
            result[key]=value
        return result
    def constant(value):
        raise ValueError("Nonfinite JSON constant: "+value)
    def number(value):
        result=float(value)
        if not isfinite(result):raise ValueError("Nonfinite JSON number")
        return result
    return json.JSONDecoder(object_pairs_hook=pairs,parse_constant=constant,parse_float=number)


def final_json(text):
    """Accept only a JSON object at line start with no trailing nonspace."""
    decoder=strict_decoder()
    for match in reversed(list(re.finditer(r"(?m)^\{",text))):
        try:obj,end=decoder.raw_decode(text,match.start())
        except ValueError:continue
        if isinstance(obj,dict) and not text[end:].strip():return obj
    raise ValueError("Original runner did not emit a final JSON object")


def read_final_json(path,*,max_bytes=MAX_RESULT_BYTES,initial_bytes=64*1024):
    """Read only a growing suffix of the log, never its entire progress history.

    Ignore a partial first line when seeking; a UTF-8 character may straddle
    the seek point. The final JSON record itself must decode strictly.
    """
    path=Path(path)
    if path.is_symlink() or not path.is_file():raise ValueError("Unsafe original stage log")
    if type(max_bytes) is not int or type(initial_bytes) is not int or not 1<=initial_bytes<=max_bytes:
        raise ValueError("Invalid bounded stage result reader configuration")
    with path.open("rb") as stream:
        size=os.fstat(stream.fileno()).st_size
        window=min(size,initial_bytes)
        while True:
            start=size-window
            stream.seek(start)
            data=stream.read(window)
            if start:
                stream.seek(start-1)
                if stream.read(1)!=b"\n":
                    newline=data.find(b"\n")
                    data=data[newline+1:] if newline>=0 else b""
            try:return final_json(data.decode("utf-8"))
            except (UnicodeDecodeError,ValueError):
                if window>=min(size,max_bytes):break
                window=min(size,max_bytes,max(window*2,1))
    raise ValueError("Original final JSON result missing or exceeds bounded result size")


def publish_json_new(path,value,*,staging_root):
    """Publish a complete receipt atomically without replacing an old receipt.

    The staging directory is outside the immutable stage journal, but on its
    filesystem. A crash may leave an orphan staging directory, never a partial
    published receipt. fsync file and destination directory for durability.
    """
    path=Path(path);staging_root=Path(staging_root)
    if path.exists() or path.is_symlink():raise FileExistsError("Original receipt already exists")
    if staging_root.is_symlink() or not staging_root.is_dir() or path.parent.is_symlink() or not path.parent.is_dir():
        raise ValueError("Unsafe original receipt publication directory")
    if path.parent.stat().st_dev!=staging_root.stat().st_dev:raise ValueError("Receipt staging must be on the original evidence volume")
    with TemporaryDirectory(dir=staging_root,prefix=".paper-receipt-") as tmp:
        staged=Path(tmp)/"receipt.json"
        with staged.open("x",encoding="utf-8") as out:
            json.dump(value,out,sort_keys=True,indent=2,allow_nan=False);out.write("\n")
            out.flush();os.fsync(out.fileno())
        os.link(staged,path,follow_symlinks=False)
        fd=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
        try:os.fsync(fd)
        finally:os.close(fd)
