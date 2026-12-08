"""Exact explicit case batch admission before any native work."""
import re
from pathlib import Path


def authorized_case_ids(ids,authorize,*,maximum=None,registered=None):
    if not isinstance(ids,(tuple,list)) or not ids or any(
        not isinstance(i,str) or not re.fullmatch(r"[A-Za-z0-9_.-]+",i) or i in (".","..") for i in ids):
        raise ValueError("Explicit safe original case IDs required")
    if len(set(ids))!=len(ids) or type(authorize) is not int or authorize!=len(ids):
        raise ValueError("Exact distinct original case authorization required")
    if maximum is not None and (type(maximum) is not int or len(ids)>maximum):
        raise ValueError("Case batch exceeds registered maximum")
    if registered is not None and not set(ids)<=set(registered):
        raise ValueError("Unknown or unavailable registered case")
    return list(ids)


def assert_fresh_physical(root,ident):
    vd=Path(root)/"physical"/ident/"vivado"
    if vd.is_symlink() or not vd.is_dir():
        raise ValueError("Missing or unsafe original prepared physical directory")
    if any((vd/n).exists() or (vd/n).is_symlink() for n in ("vivado_invocation.json","logs","reports",".launch.lock")):
        raise FileExistsError("Original physical case already attempted; no retry")
    return vd
