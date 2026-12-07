def group_of(row):
    # 0: short prompts, 1: medium prompts, 2: long prompts with long outputs,
    # 3: long prompts with short outputs.
    length = row[1]
    if length >= 3000:
        if row[3] > 16:
            return 2
        return 3
    if length >= 1024:
        return 1
    return 0


def extra_bytes(row, quantum, bpt):
    # Additional reservation the runtime charges for this row and quantum.
    generated = row[2]
    steps = quantum
    if generated + quantum == row[3]:
        steps = quantum - 1
    need = 0
    if steps:
        need = (row[1] + generated + steps - 1) * bpt
    if need < row[5]:
        need = row[5]
    return need - row[5]


def spin(count):
    # Blocks the caller for a few milliseconds while a decode runs elsewhere.
    i = 0
    while i < count:
        i += 1
    return i


def chain_action(gpu, rows, free, bpt, device_bytes):
    gib = 1073741824.0
    classes = {}
    for row in rows:
        key = row[1] + row[2] - 1
        if key in classes:
            classes[key].append(row)
        else:
            classes[key] = [row]
    best = None
    for key in classes:
        c = classes[key]
        if best is None or len(c) > len(best) or (len(c) == len(best) and c[0][2] > best[0][2]):
            best = c
    best = best[:8]
    # Decode keeps roughly five copies of the batch state alive at its peak.
    while len(best) > 1:
        size = sum([r[5] for r in best])
        local = sum([r[5] for r in best if r[4] == gpu])
        if 5.95 * gib + 5.0 * size + device_bytes - local <= 15.6 * gib:
            break
        best = best[:len(best) - 1]
    quantum = min([r[3] - r[2] for r in best])
    while quantum >= 1:
        extra = sum([extra_bytes(r, quantum, bpt) for r in best])
        if extra <= free:
            return [(gpu, [r[0] for r in best], quantum), extra]
        quantum -= 1
    return None


def prefill_action(gpu, rows, count, free, bpt, device_bytes, margin):
    gib = 1073741824.0
    length = rows[0][1]
    rows = [r for r in rows if r[1] == length]
    per = (0.0000945 * length + 0.00000010036 * length * length) * gib
    count = min(count, len(rows), 8)
    while count >= 1:
        chosen = rows[:count]
        extra = sum([extra_bytes(r, 1, bpt) for r in chosen])
        peak = 5.95 * gib + count * per + device_bytes
        if extra + margin <= free and peak <= 15.7 * gib:
            return [(gpu, [r[0] for r in chosen], 1), extra]
        count -= 1
    return None


def fallback(ready, free, bpt, device):
    started = [r for r in ready if r[2] > 0]
    if started:
        by_gpu = {}
        for row in started:
            key = (row[4], row[1] + row[2] - 1)
            if key in by_gpu:
                by_gpu[key].append(row)
            else:
                by_gpu[key] = [row]
        best = None
        for key in by_gpu:
            c = by_gpu[key]
            if best is None or len(c) > len(best):
                best = c
        gpu = best[0][4]
        if gpu != 0 and gpu != 1:
            gpu = 0
        found = chain_action(gpu, best, free, bpt, device[gpu])
        if found is not None:
            return [found[0]]
    fresh = sorted([r for r in ready if r[2] == 0], key=lambda r: (r[1], r[0]))
    if fresh:
        gpu = 0
        if device[1] < device[0]:
            gpu = 1
        found = prefill_action(gpu, fresh, 4, free, bpt, device[gpu], 0)
        if found is not None:
            return [found[0]]
        return [(gpu, [fresh[0][0]], 1)]
    if started:
        row = started[0]
        gpu = row[4]
        if gpu != 0 and gpu != 1:
            gpu = 0
        return [(gpu, [row[0]], 1)]
    return []


def decide(now, ready, busy, free, bpt, patient, fresh, started, device, decoding):
    arrived = now >= 0.62
    margin = 256 * bpt
    actions = []

    # GPU 1: medium prompts, then long prompts with short outputs.
    if not busy[1]:
        found = None
        if fresh[1]:
            rows = fresh[1]
            count = len(rows)
            wait = False
            if count == 1 and patient and now < 0.6 and now - rows[0][6] < 0.045:
                wait = True
            if count >= 3 and count % 2 == 1:
                count -= 1
            if not wait:
                found = prefill_action(1, rows, count, free, bpt, device[1], margin)
        elif started[1]:
            if (arrived or len(started[1]) >= 8 or not patient) and not decoding:
                found = chain_action(1, started[1], free, bpt, device[1])
                if found is not None:
                    decoding = True
        elif arrived or not patient:
            if fresh[3]:
                found = prefill_action(1, fresh[3], 4, free, bpt, device[1], margin)
            elif started[3] and not decoding:
                found = chain_action(1, started[3], free, bpt, device[1])
                if found is not None:
                    decoding = True
        if found is not None:
            actions.append(found[0])
            free -= found[1]

    # GPU 0: long prompts with long outputs and short prompts.
    if not busy[0]:
        found = None
        if fresh[2]:
            found = prefill_action(0, fresh[2], 4, free, bpt, device[0], margin)
        elif fresh[0]:
            found = prefill_action(0, fresh[0], 8, free, bpt, device[0], margin)
        elif arrived or not patient:
            defer = False
            for row in fresh[1]:
                defer = True
            for row in started[1]:
                if row[2] <= 1:
                    defer = True
            if not decoding and (not defer or not patient):
                if started[0]:
                    found = chain_action(0, started[0], free, bpt, device[0])
                elif started[2]:
                    found = chain_action(0, started[2], free, bpt, device[0])
        if found is not None:
            actions.append(found[0])
            free -= found[1]
    return actions


def plan(now, ready, busy, free_bytes, bytes_per_token):
    bpt = bytes_per_token
    held = 0
    device = [0, 0]
    fresh = [[], [], [], []]
    started = [[], [], [], []]
    for row in ready:
        held += row[5]
        if row[4] == 0 or row[4] == 1:
            device[row[4]] += row[5]
        if row[2] == 0:
            fresh[group_of(row)].append(row)
        else:
            started[group_of(row)].append(row)
    # Reservation held by executing actions: a multiple of 512 tokens means a
    # single-step prefill; anything else is a decode in progress.
    inflight = 2147483648 - free_bytes - held
    if inflight < 0:
        inflight = 0
    decoding = (busy[0] or busy[1]) and inflight % (512 * bpt) != 0
    actions = decide(now, ready, busy, free_bytes, bpt, True, fresh, started, device, decoding)
    if actions or not ready:
        return actions
    if busy[0] or busy[1]:
        if decoding:
            spin(400000)
        return actions
    actions = decide(now, ready, busy, free_bytes, bpt, False, fresh, started, device, decoding)
    if actions:
        return actions
    return fallback(ready, free_bytes, bpt, device)
