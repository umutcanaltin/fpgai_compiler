"""Prospective publication destination admission; no filesystem allocation."""
from pathlib import Path


def fresh_bundle(root,output,schedule):
    root=Path(root).absolute()
    output=Path(output).expanduser().absolute()
    if (root.resolve()!=root or output.resolve()!=output or output.exists()
            or output.is_symlink() or output.is_relative_to(root) and output.parent!=root):
        raise ValueError("Paper bundle needs fresh external or direct-child output root")
    # Reserve future outputs, including destinations that do not yet exist.
    reserved={root/"paper_campaign_journal",root/".paper_campaign_journal.warm-locks"}
    for stage in schedule["stages"]:
        args=stage.get("argv") or []
        for flag in ("--root","--report","--output","--plan-file","--warm-root",
                     "--smoke-root","--smoke-warm-root","--smoke-physical-root"):
            if flag not in args:continue
            path=Path(args[args.index(flag)+1]).absolute()
            if path!=root:reserved.add(path)
    if any(output.is_relative_to(path) or path.is_relative_to(output) for path in reserved):
        raise ValueError("Paper bundle overlaps registered evidence or report destination")
    parent=output.parent
    while not parent.exists():
        parent=parent.parent
    if not parent.is_dir():raise ValueError("Paper bundle parent is not a directory")
    return output
