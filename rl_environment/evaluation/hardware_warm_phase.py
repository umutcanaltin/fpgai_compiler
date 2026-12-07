"""Prospective foreground phase admission; inventory is not native evidence."""

def phase_schedule(rows,*,authorize):
    if not rows or len({r["id"] for r in rows})!=len(rows):
        raise ValueError("Unique nonempty registered phase jobs required")
    complete=[];fresh=[]
    for row in rows:
        status=row["status"]
        if status=="FRESH":
            if type(row["native_calls"]) is not int or row["native_calls"]<=0 or row["remaining_native_calls"]!=row["native_calls"]:
                raise ValueError("Invalid fresh native budget")
            fresh.append(row)
        elif status=="COMPLETE_INVENTORY_REQUIRES_AUDIT":
            if row["remaining_native_calls"]!=0 or row["completed_native_call_inventory"]!=row["native_calls"]:
                raise ValueError("Invalid completed native inventory")
            complete.append(row)
        else:
            raise ValueError("Phase blocked by partial/unsafe job; audit and resume explicitly: "+row["id"])
    total=sum(r["native_calls"] for r in fresh)
    if type(authorize) is not int or authorize<0 or authorize!=total:
        raise ValueError("Exact remaining phase authorization required")
    return complete,fresh,total
