"""Control-flow-aware scoreboard checks and advisory scheduling diagnostics."""
from collections import deque
from dataclasses import dataclass

from isa import FIELDS


@dataclass(frozen=True, order=True)
class Finding:
    pc: int
    severity: str
    code: str
    detail: str


def registers(start, width):
    if start == 255:
        return 0
    return ((1 << width) - 1) << start


@dataclass
class Effects:
    pipe: str
    reads: int
    writes: int
    sources: list
    accumulator: int
    malformed: list


def operands(ins):
    name = ins.form.name
    f = ins.values
    tensor = name.startswith(("HMMA.", "IMMA.", "QMMA."))
    load = name.startswith(("LDG.", "LDS"))
    store = name.startswith(("STG.", "STS"))
    xu = name.startswith(("F2I.", "F2F.", "I2FP.", "I2IP.", "F2FP.", "POPC"))
    widths = {}
    if tensor:
        if name.startswith("HMMA.884."):
            widths.update(D=2, A=2, B=2, C=2)
        elif name.startswith("HMMA.16816.F16"):
            widths.update(D=2, A=4, B=2, C=2)   # FP16 accumulate: D/C are 2-register
        else:
            widths.update(D=4, A=4, B=2, C=4)
    if name.startswith(("IMAD.WIDE", "LDG.", "STG.")):
        widths["A" if load or store else "D"] = 2
        if not load and not store:
            widths["C"] = 2
    if load or store:
        parts = name.split(".")
        width = 4 if "128" in parts else 2 if "64" in parts else 1
        if name.startswith("LDSM."):
            width = int(parts[-1])
        widths["B" if store else "D"] = width
    reads = writes = 0
    sources = []
    malformed = []
    for key, value in f.items():
        kind = FIELDS[key].kind
        if kind == "reg":
            width = widths.get(key, 1)
            if value != 255 and width > 1 and (value % width or value + width > 255):
                malformed.append(f"R{value} is not a valid {width}-register bundle")
            bits = registers(value, width)
            if key == "D":
                writes |= bits
            else:
                reads |= bits
                if value != 255:
                    sources.append((key, value))
        elif kind == "pred" and value != 7:
            if key == "P":
                writes |= 1 << (256 + value)
            else:
                reads |= 1 << (256 + value)
    if ins.guard & 7 != 7:
        reads |= 1 << (256 + (ins.guard & 7))
    if tensor:
        pipe = name.split(".")[0]
    elif load or store:
        pipe = "LSU"
    elif name.startswith("MUFU."):
        pipe = "SFU"
    elif xu:
        # Conversions that ptxas schedules by fixed latency and never barriers.
        # F2I keeps the variable-latency class the pack itself assumes.
        pipe = "XU_FIXED" if name.startswith(("F2FP", "I2IP", "I2FP", "POPC")) else "XU"
    elif name == "S2R" or name.startswith("SHFL."):
        pipe = "OTHER_VARIABLE"
    else:
        pipe = "ALU"
    accumulator = registers(f["C"], widths["C"]) if tensor else 0
    return Effects(pipe, reads, writes, sources, accumulator, malformed)


# Six write-barrier register sets, six read-barrier register sets, XU live
# barrier mask, then remaining issue cycles -> pending tensor result registers.
# Pointwise union merges predecessors. Every component has finite height.
TENSOR_LATENCY = 24
EMPTY = (0,) * (13 + TENSOR_LATENCY)

# SM120 decoupled instructions read their sources when the pipe serves them, not at
# issue: memory, shuffles, the SFU, conversions, constant loads and atomics. A later
# write to such a register must first wait on the reader's read barrier (or its write
# barrier, which retires after the read). Source: Mesa NAK sm120_instr_latencies.rs
# and NVIDIA's SM100 reg_war tables, as used by the pack's audit_sass.py --sm120.
LATE_READERS = ("LDG", "LDS", "LDSM", "LD", "LDC", "STG", "STS", "ST", "SHFL", "ATOM",
                "ATOMS", "RED", "MUFU", "F2F", "F2I", "I2F", "FRND", "POPC", "FLO",
                "BREV", "MATCH")
PREDICATE_DEFINERS = ("ISETP", "FSETP", "PSETP", "PLOP3", "VOTE")


def is_late_reader(name):
    """Match the pack's rule: a listed opcode, followed by '.' or end of name."""
    return any(name == p or name.startswith(p + ".") for p in LATE_READERS)


# Dependent-issue latency. A fixed-latency result may not be consumed until the
# producer has had this many cycles. Table from PORTING_SM120.md, read off ptxas
# schedules: FMA->FMA stays 4, ALU->ALU becomes 5 on SM120, mixed FMA/ALU is 5, and
# an IMAD.WIDE feeding a memory address needs 5. Fixed-latency pipes only; variable
# latency (MUFU, SHFL, memory, F2I) is guarded by scoreboards instead.
FMA_PIPE = ("FFMA", "FMUL", "FADD", "IMAD", "HFMA2", "HMUL2", "HADD2")
ALU_PIPE = ("IADD3", "IADD", "LOP3", "SHF", "ISETP", "FSETP", "FMNMX", "VIMNMX",
            "F2FP", "I2IP", "I2FP", "LEA", "PRMT", "MOV", "SEL", "FSEL", "POPC")
MEM_PIPE = ("LDG", "STG", "LDS", "STS", "LDSM")


def pipe_class(name):
    for group, label in ((FMA_PIPE, "FMA"), (ALU_PIPE, "ALU"), (MEM_PIPE, "MEM")):
        if any(name == p or name.startswith(p + ".") for p in group):
            return label
    return "OTHER"


def required_latency(producer, consumer, arch):
    if producer == "FMA" and consumer == "FMA":
        return 4
    if producer == "ALU" and consumer == "ALU":
        return 5 if arch == "SM120" else 4
    if producer in ("FMA", "ALU") and consumer in ("FMA", "ALU"):
        return 5
    return 0


def dependent_issue(insns, arch):
    """Fixed-latency results consumed sooner than the ISA allows."""
    if not insns or arch != "SM120":
        return []
    found = []
    seen = set()
    clock = {}
    elapsed = 0
    for ins in insns:
        effect = operands(ins)
        consumer = pipe_class(ins.form.name)
        for reg in reg_indices(effect.reads & ((1 << 256) - 1)):
            entry = clock.get(reg)
            if entry is None:
                continue
            producer, written_at = entry
            need = required_latency(producer, consumer, arch)
            if need and elapsed - written_at < need:
                key = (ins.pc, reg)
                if key not in seen:
                    seen.add(key)
                    found.append(Finding(ins.pc, "warning", "dependent-issue",
                                         f"R{reg} from {producer} producer used "
                                         f"{elapsed - written_at} cycles later, needs {need}"))
        producer = "MEM" if ins.form.name.startswith("IMAD.WIDE") else pipe_class(ins.form.name)
        if producer in ("FMA", "ALU", "MEM"):
            for reg in reg_indices(effect.writes & ((1 << 256) - 1)):
                clock[reg] = (producer, elapsed)
        elapsed += max(ins.control.stall, 1)
        if ins.form.name == "BRA":
            clock.clear()      # the taken path may not match the fallthrough
        elif ins.form.name == "EXIT":
            break
    return found


def barrier_latency(insns, arch):
    """SM120: a barrier set by an instruction is not visible for one more cycle.

    The pack's SASS_STALL raises any scoreboard-setting instruction to stall >= 2 to
    cover this. This check verifies the property on the bytes instead of trusting the
    macro: a wait on barrier b must come at least 2 issue cycles after b was set.
    """
    if not insns or arch != "SM120":
        return []
    found = []
    seen = set()
    set_at = {}
    elapsed = 0
    for ins in insns:
        c = ins.control
        for b in range(6):
            if c.wait >> b & 1 and b in set_at and elapsed - set_at[b] < 2:
                key = (ins.pc, b)
                if key not in seen:
                    seen.add(key)
                    found.append(Finding(ins.pc, "warning", "barrier-latency",
                                         f"waits on barrier {b} {elapsed - set_at[b]} cycle(s) "
                                         f"after it was set, needs 2"))
        for b in (c.wr, c.rd):
            if b < 6:
                set_at[b] = elapsed
        elapsed += max(c.stall, 1)
        if ins.form.name == "BRA":
            set_at.clear()
        elif ins.form.name == "EXIT":
            break
    return found


def reg_indices(bits):
    while bits:
        bit = bits & -bits
        yield bit.bit_length() - 1
        bits ^= bit


def guards_exclusive(reader, writer):
    """A read and a write under opposite polarities of one predicate never collide."""
    return (reader is not None and writer is not None and reader[0] == writer[0]
            and reader[1] != writer[1])


def late_reads(insns, arch):
    """SM120: flag writes to registers a decoupled instruction may still need."""
    if arch != "SM120" or not insns:
        return []
    base = insns[0].pc
    effects = list(map(operands, insns))
    edges = []
    for idx, (ins, effect) in enumerate(zip(insns, effects)):
        successors = []
        if ins.form.name == "BRA" and ins.guard != 15:
            target = ins.branch_target() - base
            if 0 <= target < len(insns) * 16 and target % 16 == 0:
                successors.append(target // 16)
        if (ins.form.name not in ("BRA", "EXIT") or ins.guard != 7) and idx + 1 < len(insns):
            successors.append(idx + 1)
        edges.append(successors)

    def guard_of(ins):
        if ins.guard & 7 == 7:
            return None
        return (ins.guard & 7, bool(ins.guard & 8))

    incoming = [None] * len(insns)
    queue = deque([0])
    incoming[0] = frozenset()
    found = []
    seen = set()
    while queue:
        i = queue.popleft()
        ins, effect = insns[i], effects[i]
        c = ins.control
        # A waited barrier retires every pending read that depends on it.
        live = {e for e in incoming[i]
                if not any(b < 6 and c.wait >> b & 1 for b in e[1:3])}
        guard = guard_of(ins)
        if ins.form.name.startswith(PREDICATE_DEFINERS) and "P" in ins.values:
            redefined = ins.values["P"]
            live = {(r, rd, wr, None if g and g[0] == redefined else g, reader)
                    for r, rd, wr, g, reader in live}
        for reg, _, _, reader_guard, reader in live:
            if i == reader or not (effect.writes >> reg & 1):
                continue
            if guards_exclusive(reader_guard, guard):
                continue
            label = f"R{reg}" if reg < 256 else f"P{reg - 256}"
            key = (insns[reader].pc, ins.pc, label)
            if key in seen:
                continue
            seen.add(key)
            found.append(Finding(ins.pc, "warning", "late-read",
                                 f"{label} written here before the decoupled read issued "
                                 f"at {insns[reader].pc:#x} has retired"))
        name = ins.form.name
        if is_late_reader(name):
            pending = set()
            for reg in reg_indices(effect.reads & ((1 << 256) - 1)):
                pending.add((reg, c.rd if c.rd < 6 else 7, c.wr if c.wr < 6 else 7, guard, i))
            live = live | pending
        out = frozenset(live)
        for nxt in edges[i]:
            merged = incoming[nxt] | out if incoming[nxt] is not None else out
            if incoming[nxt] != merged:
                incoming[nxt] = merged
                queue.append(nxt)
    return found


def reg_list(bits):
    result = []
    while bits:
        bit = bits & -bits
        i = bit.bit_length() - 1
        result.append(f"P{i-256}" if i >= 256 else f"R{i}")
        bits ^= bit
    return ",".join(result)


def audit(insns, all_entries=False, arch="SM86"):
    """Analyze a kernel; for raw concatenated images seed all potential entries."""
    if not insns:
        raise ValueError("empty kernel")
    base = insns[0].pc
    effects = list(map(operands, insns))
    edges = []
    found = set()

    def report(ins, category, detail, level="warning"):
        found.add(Finding(ins.pc, level, category, detail))

    for idx, (ins, effect) in enumerate(zip(insns, effects)):
        name = ins.form.name
        c = ins.control
        if c.stall >= 12 and not c.yield_hint:
            report(ins, "stall-yield", "stall 12..15 with the no-yield bit", "error")
        if c.wr == 6 or c.rd == 6:
            report(ins, "barrier-index", "barrier 6 is reserved", "error")
        if arch == "SM120" and c.stall == 0 and not c.yield_hint:
            report(ins, "stall-yield", "stall 0 without the yield bit", "error")
        if c.wr < 6 and c.wr == c.rd:
            report(ins, "barrier-alias", "same read and write barrier on one instruction")
        for problem in effect.malformed:
            report(ins, "register-bundle", problem, "error")
        if effect.pipe in ("XU", "SFU", "LSU", "OTHER_VARIABLE") and effect.writes and c.wr == 7:
            report(ins, "untracked-result", f"{effect.pipe} result has no write barrier")
        # Three distinct scalar sources in one two-port bank are a potential
        # throughput cost. Reuse/cache state is not recoverable from raw SASS.
        if effect.pipe == "ALU":
            for parity in (0, 1):
                same = {v for _, v in effect.sources if v % 2 == parity}
                if len(same) > 2:
                    report(ins, "register-bank", f"same-bank sources {sorted(same)}", "note")
        successors = []
        if name == "BRA" and ins.guard != 15:
            target = ins.branch_target()
            delta = target - base
            if delta % 16 or not 0 <= delta < len(insns)*16:
                report(ins, "branch-target", f"outside kernel or misaligned: {target:#x}", "error")
            else:
                successors.append(delta // 16)
        if (name not in ("BRA", "EXIT") or ins.guard != 7) and idx+1 < len(insns):
            successors.append(idx+1)
        edges.append(successors)

    incoming = [None] * len(insns)
    entries = range(len(insns)) if all_entries else (0,)
    queue = deque(entries)
    queued = set(entries)
    for i in entries:
        incoming[i] = EMPTY
    while queue:
        i = queue.popleft()
        queued.discard(i)
        ins, effect = insns[i], effects[i]
        c = ins.control
        state = list(incoming[i])
        state[12] &= ~c.wait
        for b in range(6):
            if c.wait & (1 << b):
                state[b] = state[b+6] = 0
        if ins.guard != 15:
            for b in range(6):
                raw = state[b] & effect.reads
                waw = state[b] & effect.writes
                war = state[b+6] & effect.writes
                for reason, bits in (("RAW", raw), ("WAW", waw), ("WAR", war)):
                    if bits:
                        report(ins, "scoreboard-" + reason, f"B{b}: {reg_list(bits)}")
            if c.wr < 6:
                if state[12] & (1 << c.wr):
                    report(ins, "xu-barrier-reuse", f"B{c.wr} reassigned before wait", "error")
                state[c.wr] |= effect.writes
                if effect.pipe in ("XU", "SFU"):
                    state[12] |= 1 << c.wr
            if c.rd < 6:
                state[c.rd+6] |= effect.reads
            # MMA has a dedicated accumulator bypass. Early reads through A/B
            # or a non-MMA instruction still need the complete result.
            ordinary = effect.reads
            if effect.pipe in ("HMMA", "IMMA", "QMMA"):
                w_a = 2 if name.startswith("HMMA.884.") else 4
                ordinary = (ordinary & ~effect.accumulator |
                            registers(ins.values["A"],w_a) | registers(ins.values["B"],2))
            for regs in state[13:]:
                if regs & ordinary:
                    report(ins, "tensor-latency",
                           f"{reg_list(regs & ordinary)} inside {TENSOR_LATENCY}-cycle issue window")
            if effect.pipe in ("HMMA", "IMMA", "QMMA"):
                state[-1] |= effect.writes
        # Static stall is a lower bound on issue spacing. Hardware issue delays,
        # stalls for waits, and path predicate correlations can reduce warnings.
        advance = max(c.stall, 1)
        state[13:] = state[13+advance:] + [0] * advance
        out = tuple(state)
        for nxt in edges[i]:
            old = incoming[nxt]
            merged = out if old is None else tuple(a | b for a,b in zip(old,out))
            if old != merged:
                incoming[nxt] = merged
                if nxt not in queued:
                    queue.append(nxt)
                    queued.add(nxt)
    return sorted(found | set(late_reads(insns, arch)) | set(dependent_issue(insns, arch))
                  | set(barrier_latency(insns, arch)))
