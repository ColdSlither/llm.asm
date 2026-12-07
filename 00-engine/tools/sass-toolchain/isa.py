"""Shared SM70/SM86/SM89/SM120 instruction forms. Offsets count bits from the low word."""
from dataclasses import dataclass
import re
import struct

FULL = (1 << 128) - 1
SCHEDULE = ((1 << 21) - 1) << 105
GUARD = 15 << 12
SPECIAL = {0: "SR_LANEID", 33: "SR_TID.X", 34: "SR_TID.Y", 35: "SR_TID.Z",
           37: "SR_CTAID.X", 38: "SR_CTAID.Y", 39: "SR_CTAID.Z"}
NUMBER = r"[+-]?(?:0x[0-9a-f]+|\d+)"
FLOAT = r"[+-]?(?:0x[0-9a-f]+|(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?|inf)"
REGISTER = r"R(?:Z|\d+)"
PREDICATE = r"P(?:T|[0-6])"


@dataclass(frozen=True)
class Field:
    pos: int
    width: int
    kind: str

    @property
    def mask(self):
        return ((1 << self.width) - 1) << self.pos

    def extract(self, word):
        return (word & self.mask) >> self.pos

    def place(self, n):
        return n << self.pos

    def parse(self, token, pc, labels):
        upper = token.upper()
        if self.kind == "reg":
            n = 255 if upper == "RZ" else int(token[1:])
        elif self.kind == "ureg":
            n = 255 if upper == "URZ" else int(token[2:])
        elif self.kind == "pred":
            n = 7 if upper == "PT" else int(token[1:])
        elif self.kind == "special":
            n = next((i for i, name in SPECIAL.items() if name == upper), None)
            if n is None:
                raise ValueError(f"unknown special register {token}")
        elif self.kind == "float" and "0x" not in token.lower():
            n, = struct.unpack("<I", struct.pack("<f", float(token)))
        elif self.kind == "target" and token in labels:
            n = labels[token]
        else:
            n = int(token, 0)
        if self.kind == "cbuf":
            if n % 4:
                raise ValueError(f"unaligned constant address {token}")
            n //= 4
        if self.kind == "cbuf8":
            if n % 8:
                raise ValueError(f"constant address {token} is not 8-byte aligned")
            n //= 8
        if self.kind == "target":
            n -= pc + 16
            if n % 16:
                raise ValueError(f"unaligned branch target {token}")
        signed = self.kind in ("target", "offset", "imm")
        limit = 1 << self.width
        lower = -(limit // 2) if signed else 0
        upper_bound = limit // 2 if self.kind in ("target", "offset") else limit
        if not lower <= n < upper_bound:
            raise ValueError(f"{token} exceeds {self.width}-bit {self.kind} field")
        return n % limit

    def format(self, n, pc):
        if self.kind == "reg":
            return "RZ" if n == 255 else f"R{n}"
        if self.kind == "ureg":
            return "URZ" if n == 255 else f"UR{n}"
        if self.kind == "pred":
            return "PT" if n == 7 else f"P{n}"
        if self.kind == "special":
            if n not in SPECIAL:
                raise ValueError(f"unsupported S2R special register {n:#x}")
            return SPECIAL[n]
        if self.kind in ("target", "offset") and n >> (self.width - 1):
            n -= 1 << self.width
        if self.kind == "target":
            n += pc + 16
        if self.kind == "cbuf":
            n *= 4
        if self.kind == "cbuf8":
            n *= 8
        # Hex FP32 spelling preserves all bits, including signed zero and NaNs.
        return hex(n)


FIELDS = {key: Field(pos, width, kind) for key, pos, width, kind in (
    ("D",16,8,"reg"), ("A",24,8,"reg"), ("B",32,8,"reg"), ("C",64,8,"reg"),
    ("I",32,32,"imm"), ("F",32,32,"float"), ("O",40,24,"offset"),
    ("K",40,14,"cbuf"), ("L",72,8,"uint"), ("H",32,16,"uint"),
    ("N",32,5,"uint"), ("J",53,5,"uint"), ("T",32,50,"target"),
    ("P",81,3,"pred"), ("Q",87,3,"pred"), ("S",72,8,"special"),
    ("U",16,8,"ureg"), ("K8",40,14,"cbuf8"), ("V",32,8,"ureg"), ("W",64,8,"ureg"))}


class Target120:
    """SM120 branch offset.

    Blackwell moved the branch displacement: it counts 4-byte units and lives in
    two ranges, lo[23:16] (low 8 bits) and hi[81:34] (remaining 48). Verified
    against ptxas 13.3 sm_120 forward, backward and self branches.
    """
    pos = 16
    width = 56
    kind = "target120"
    mask = ((1 << 8) - 1) << 16 | ((1 << 48) - 1) << 34

    def parse(self, token, pc, labels):
        n = labels[token] if token in labels else int(token, 0)
        offset = n - (pc + 16)
        if offset % 4:
            raise ValueError(f"unaligned branch target {token}")
        units = offset // 4
        if not -(1 << 55) <= units < (1 << 55):
            raise ValueError(f"{token} exceeds 56-bit branch displacement")
        return units

    def place(self, units):
        return ((units & 0xFF) << 16) | (((units >> 8) & ((1 << 48) - 1)) << 34)

    def extract(self, word):
        units = (((word >> 34) & ((1 << 48) - 1)) << 8) | ((word >> 16) & 0xFF)
        return units - (1 << 56) if units >> 55 else units

    def format(self, units, pc):
        return hex(units * 4 + pc + 16)


FIELDS["T120"] = Target120()
PATTERNS = {"reg": REGISTER, "pred": PREDICATE, "special": r"SR_[\w.]+",
            "ureg": r"UR(?:Z|\d+)",
            "target120": rf"(?:{NUMBER}|[A-Za-z_]\w*)",
            "float": FLOAT, "target": rf"(?:{NUMBER}|[A-Za-z_]\w*)"}
FORMS = {}
OPCODES = {}


ALL_ARCHES = ("SM70", "SM86", "SM89", "SM120")
SM8X = ("SM86", "SM89")
SM8X120 = ("SM86", "SM89", "SM120")
SM120 = ("SM120",)
ARCH4 = ("SM70", "SM86", "SM89", "SM120")


class Form:
    def __init__(self, name, lo, hi, template="", guarded=True, ada_only=False, arches=None):
        self.name = name
        self.base = lo | (hi << 64)
        self.template = template
        self.guarded = guarded
        self.ada_only = ada_only
        self.arches = ("SM89",) if ada_only else (ALL_ARCHES if arches is None else tuple(arches))
        self.keys = re.findall(r"\{(\w+)\}", template)
        pattern = re.escape(template).replace(r"\ ", r"\s*")
        mask = SCHEDULE | (GUARD if guarded else 0)
        for key in self.keys:
            field = FIELDS[key]
            mask |= field.mask
            value = PATTERNS.get(field.kind, NUMBER)
            pattern = pattern.replace(r"\{" + key + r"\}", f"(?P<{key}>{value})")
        self.operands = re.compile(pattern, re.I)
        self.fixed = FULL ^ mask
        assert self.base & mask == 0, (name, template)
        FORMS.setdefault(name, []).append(self)
        OPCODES.setdefault(lo & 0xfff, []).append(self)


def form(name, lo, hi, template="", guarded=True, ada_only=False, arches=None):
    Form(name, lo, hi, template, guarded, ada_only, arches)


form("NOP", 0x7918, 0, guarded=False, arches=ARCH4)
form("EXIT", 0x094d, 0x3800000, arches=ARCH4)
form("BRA", 0x0947, 0x3800000, "{T}", arches=("SM70", "SM86", "SM89"))
form("BAR.SYNC", 0x7b1d, 0, "0x0", guarded=False, arches=("SM70", "SM86", "SM89"))
form("S2R", 0x0919, 0, "{D}, {S}", arches=ARCH4)
form("IMAD.MOV.U32", 0xff000624, 0x78e00ff, "{D}, RZ, RZ, c[0x0][{K}]", arches=("SM70", "SM86", "SM89"))
form("IMAD.MOV.U32", 0xff000424, 0x78e00ff, "{D}, RZ, RZ, {I}")
form("IADD3", 0x0210, 0x7ffe000, "{D}, {A}, {B}, {C}")
form("IADD3", 0x0810, 0x7ffe000, "{D}, {A}, {I}, {C}")
form("IADD3", 0x0210, 0x7ffe800, "{D}, {A}, {B}, -{C}")
for name, opcode in [("IMAD.U32", 0x224), ("IMAD.WIDE.U32", 0x225)]:
    form(name, opcode, 0x78e0000, "{D}, {A}, {B}, {C}")
    form(name, opcode + 0x600, 0x78e0000, "{D}, {A}, {I}, {C}")

form("LOP3.LUT", 0x0212, 0x78e0000, "{D}, {A}, {B}, {C}, {L}, !PT")
form("LOP3.LUT", 0x0812, 0x78e0000, "{D}, {A}, {I}, {C}, {L}, !PT")
form("SHF.R.U32.HI", 0x0819, 0x11600, "{D}, {A}, {N}, {C}")
form("SHF.R.U32", 0x0819, 0x1600, "{D}, {A}, {N}, {C}")
form("SHF.L.U32", 0x0219, 0x600, "{D}, {A}, {B}, {C}")
form("PRMT", 0x0816, 0, "{D}, {A}, {H}, {C}")
form("IDP.4A.S8.S8", 0x0226, 0x600, "{D}, {A}, {B}, {C}")
form("IMMA.16832.S8.S8", 0x0237, 0x405c00, "{D}, {A}.ROW, {B}.COL, {C}", arches=SM8X120)
# Ada FP8 forms from ptxas 12.8 sm_89 (m16n8k32 with FP32 accumulation).
for a, a_flag in [("E4M3", 0), ("E5M2", 0x4000)]:
    for b, b_flag in [("E4M3", 0), ("E5M2", 0x8000)]:
        form(f"QMMA.16832.F32.{a}.{b}", 0x027a, 0x2c00 | a_flag | b_flag,
             "{D}, {A}.ROW, {B}.COL, {C}", ada_only=True)
form("HMMA.16816.F32", 0x023c, 0x1800, "{D}, {A}, {B}, {C}", arches=SM8X120)
form("HMMA.16816.F16", 0x023c, 0x0800, "{D}, {A}, {B}, {C}", arches=SM8X120)
form("I2IP.S8.S32.SAT", 0x0239, 0x1000, "{D}, {A}, {B}, {C}", arches=SM8X)
form("F2FP.PACK_AB", 0x023e, 0xff, "{D}, {A}, {B}", arches=SM8X120)
for pred, bit in [("PT", 0x3800000), ("!PT", 0x7800000)]:
    form("IMNMX", 0x0817, bit | 0x200, "{D}, {A}, {I}, " + pred, arches=SM8X)
    form("IMNMX.U32", 0x0217, bit, "{D}, {A}, {B}, " + pred, arches=SM8X)
    form("FMNMX", 0x0209, bit, "{D}, {A}, {B}, " + pred)
    form("FMNMX", (1 << 62) | 0x0209, bit, "{D}, {A}, |{B}|, " + pred)
for cmp, cond in enumerate(("LT", "EQ", "LE", "GT", "NE", "GE"), 1):
    for suffix, sign in [(".U32", 0), ("", 0x200)]:
        name = f"ISETP.{cond}{suffix}.AND"
        hi = 0x3f00070 | sign | cmp << 12
        form(name, 0x020c, hi, "{P}, PT, {A}, {B}, PT")
        form(name, 0x080c, hi, "{P}, PT, {A}, {I}, PT")
    form(f"FSETP.{cond}.AND", 0x020b, 0x3f00000 | cmp << 12, "{P}, PT, {A}, {B}, PT")

form("I2FP.F32.S32", 0x245, 0x201400, "{D}, {B}", arches=SM8X120)
for name, opcode, hi in [("F2I.NTZ",0x305,0x203100), ("POPC",0x309,0)]:
    form(name, opcode, hi, "{D}, {B}")
for code, name in enumerate(("COS", "SIN", "EX2", "LG2", "RCP", "RSQ")):
    form("MUFU." + name, 0x308, code << 10, "{D}, {B}")
for name, opcode in [("SEL",0x207), ("FSEL",0x208)]:
    form(name, opcode, 0, "{D}, {A}, {B}, {Q}")
form("VOTE.ANY", 0x806, 0x100, "{D}, {P}, {Q}")

for name, opcode, hi in [("FADD",0x221,0), ("FMUL",0x220,0x400000)]:
    form(name, opcode, hi, "{D}, {A}, {B}")
    form(name, 0x421 if name == "FADD" else 0x820, hi, "{D}, {A}, {F}")
form("FADD", (1 << 63) | 0x221, 0, "{D}, {A}, -{B}")
form("FFMA", 0x223, 0, "{D}, {A}, {B}, {C}")
form("FFMA", 0x223, 0x100, "{D}, -{A}, {B}, {C}")
form("FFMA", 0x223, 0x800, "{D}, {A}, {B}, -{C}")
form("FFMA", 0x823, 0, "{D}, {A}, {F}, {C}")
form("HADD2", 0x230, 0, "{D}, {A}, {B}")
form("HFMA2", 0x231, 0, "{D}, {A}, {B}, {C}")
form("HFMA2", 0x231, 0x100000, "{D}, {A}, {B}, -{C}")
form("HMUL2", 0x232, 0, "{D}, {A}, {B}")
for half, lo in enumerate([0x20000000ff000230, 0x30000000ff000230]):
    form("HADD2.F32", lo, 0x4100, "{D}, -RZ, {B}" + f".H{half}_H{half}", arches=SM8X120)
for name, mode in [("BFLY", 3 << 58), ("IDX", 0)]:
    form("SHFL." + name, mode | 0x1f0000000f89, 0xe0000, "PT, {D}, {A}, {J}, 0x1f")

for suffix, size in [(".U8",0), (".S8",1), (".U16",2), ("",4), (".64",5), (".128",6)]:
    form("LDG.E" + suffix, 0x3f00000981, 0xc1e1100 | size << 9, "{D}, [{A}.64+{O}]", arches=SM8X)
    if suffix != ".S8":
        form("STG.E" + suffix, 0x986, 0xc10113f | size << 9, "[{A}.64+{O}], {B}", arches=SM8X)
    if size >= 2:
        form("LDS" + suffix, 0x984, size << 9, "{D}, [{A}+{O}]")
        form("STS" + suffix, 0x388, size << 9, "[{A}+{O}], {B}")
for transpose, flag in [("M88",0), ("MT88",0x4000)]:
    for width in (2, 4):
        form(f"LDSM.16.{transpose}.{width}", 0x83b, flag | width << 7, "{D}, [{A}+{O}]", arches=SM8X120)


# Immediate SEL form (shared across SM70/SM86/SM89)
form("SEL", 0x0807, 0, "{D}, {A}, {I}, {Q}")

# Volta SM70 forms (verified against CUDA 12.9.2 ptxas / nvdisasm -b SM70)
form("F2F.F16.F32", 0x0304, 0x00200800, "{D}, {B}", arches=("SM70",))
for half, hi in enumerate((0x4800, 0x4c00)):
    form("HADD2.F32", 0xa00000ff00000230, hi, "{D}, {A}" + f".H{half}_H{half}, -RZ.H0_H0", arches=("SM70",))
for step in range(4):
    form(f"HMMA.884.F32.F32.STEP{step}", 0x0236, 0x5400 | (step << 15),
         "{D}, {A}.ROW, {B}.COL, {C}", arches=("SM70",))
    form(f"HMMA.884.F32.F32.STEP{step}", 0x0236, 0x5000 | (step << 15),
         "{D}, {A}.ROW, {B}.ROW, {C}", arches=("SM70",))
for suffix, size in [(".U8",0), (".S8",1), (".U16",2), ("",4), (".64",5), (".128",6)]:
    form("LDG.E" + suffix + ".SYS", 0x0381, 0x001ee100 | size << 9, "{D}, [{A}+{O}]", arches=("SM70",))
    if suffix != ".S8":
        form("STG.E" + suffix + ".SYS", 0x0386, 0x0010e100 | size << 9, "[{A}+{O}], {B}", arches=("SM70",))
form("LDG.E.STRONG.SYS", 0x0381, 0x001f6900, "{D}, [{A}+{O}]", arches=("SM70",))
form("LDG.E.128.STRONG.SYS", 0x0381, 0x001f6d00, "{D}, [{A}+{O}]", arches=("SM70",))
form("STG.E.STRONG.SYS", 0x0386, 0x00116900, "[{A}+{O}], {B}", arches=("SM70",))
form("MEMBAR.ALL.SYS", 0x0992, 0x0000b000, "", arches=("SM70",))
form("ERRBAR", 0x09ab, 0, "", arches=("SM70",))
form("CCTL.IVALL", 0xff00098f, 0x02000000, "", arches=("SM70",))
form("WARPSYNC", 0xffffffff00007948, 0x03800000, "0xffffffff", guarded=False, arches=("SM70",))
form("LDG.E.EF.SYS", 0x0381, 0x000ee900, "{D}, [{A}+{O}]", arches=("SM70",))
form("LDG.E.EF.64.SYS", 0x0381, 0x000eeb00, "{D}, [{A}+{O}]", arches=("SM70",))
form("LDG.E.EF.128.SYS", 0x0381, 0x000eed00, "{D}, [{A}+{O}]", arches=("SM70",))
form("LDG.E.EF.S8.SYS", 0x0381, 0x000ee300, "{D}, [{A}+{O}]", arches=("SM70",))
form("LDG.E.EF.U16.SYS", 0x0381, 0x000ee500, "{D}, [{A}+{O}]", arches=("SM70",))
form("LDG.E.CONSTANT.SYS", 0x0381, 0x001e6900, "{D}, [{A}+{O}]", arches=("SM70",))
form("LDG.E.64.CONSTANT.SYS", 0x0381, 0x001e6b00, "{D}, [{A}+{O}]", arches=("SM70",))
form("LDG.E.128.CONSTANT.SYS", 0x0381, 0x001e6d00, "{D}, [{A}+{O}]", arches=("SM70",))


# --- SM120 (Blackwell consumer) -------------------------------------------------
# Bases derived from ptxas 13.3 -arch=sm_120 output and checked by byte-exact
# round trip over a real compiled kernel (see test_sm120.py). Blackwell is not
# encoding-compatible with SM80x: the constant bank moved to LDC/LDCU, three
# operand IADD3 collapsed to two operand IADD, IMNMX became VIMNMX.S32, uniform
# registers got their own 8-bit fields, and the branch displacement now counts
# 4-byte units in two ranges (see Target120).
form("BRA", 0x0947, 0x3800000, "{T120}", arches=SM120)
form("LDC", 0xff000b82, 0x0800, "{D}, c[0x0][{K}]", arches=SM120)
form("LDC.64", 0xff000b82, 0x0a00, "{D}, c[0x0][{K}]", arches=SM120)
form("LDCU", 0xff0007ac, 0x08000800, "{U}, c[0x0][{K8}]", arches=SM120)
form("LDCU.64", 0xff0007ac, 0x08000a00, "{U}, c[0x0][{K8}]", arches=SM120)
form("IADD", 0x0235, 0x078e0000, "{D}, {A}, {B}", arches=SM120)
form("VIMNMX.S32", 0x0248, 0x3f00100, "{D}, {A}, {B}, {P}", arches=SM120)
form("VIMNMX.S32", 0x0248, 0x7f00100, "{D}, {A}, {B}, !{P}", arches=SM120)
form("S2UR", 0x09c3, 0, "{U}, {S}", arches=SM120)
form("PRMT", 0x0816, 0, "{D}, {A}, {H}, {C}", arches=SM120)
form("CCTL.IVALL", 0xff00798f, 0x2000000, "", guarded=False, arches=SM120)

# SM120 carries DEFER_BLOCKING (hi bit 16) on BAR.SYNC. The pack sets it because the
# plain form produced wrong prefill tokens and Xid 13 on a real 5090.
form("BAR.SYNC", 0x7b1d, 0x10000, "0x0", guarded=False, arches=SM120)
# I2IP keeps its opcode; .SAT moved from hi[12] to hi[10].
form("I2IP.S8.S32.SAT", 0x0239, 0x1400, "{D}, {A}, {B}, {C}", arches=SM120)
# VIMNMX is the SM120 replacement for IMNMX, including its immediate forms.
form("VIMNMX.S32", 0x0848, 0x3f00100, "{D}, {A}, {I}, {P}", arches=SM120)
form("VIMNMX.S32", 0x0848, 0x7f00100, "{D}, {A}, {I}, !{P}", arches=SM120)
# The uniform descriptor field is 8 bits on SM120, so URZ is 0xff rather than 0x3f.
# Same opcodes as SM86; only the zero-descriptor constant changes.
for suffix, size in [(".U8",0), (".S8",1), (".U16",2), ("",4), (".64",5), (".128",6)]:
    form("LDG.E" + suffix, 0xFF00000981, 0xC1E1100 | size << 9,
         "{D}, [{A}.64+{O}]", arches=SM120)
    if suffix != ".S8":
        form("STG.E" + suffix, 0x986, 0xC1011FF | size << 9,
             "[{A}.64+{O}], {B}", arches=SM120)
# Real descriptor form. ptxas emits `desc[URn]` with the uniform index in lo[39:32]
# for loads and hi[7:0] for stores. Registered after the URZ form so that a zero
# descriptor still decodes without a `desc[...]` prefix.
for suffix, size in [(".U8",0), (".S8",1), (".U16",2), ("",4), (".64",5), (".128",6)]:
    form("LDG.E" + suffix, 0x0981, 0xC1E1100 | size << 9,
         "{D}, desc[{V}][{A}.64+{O}]", arches=SM120)
    if suffix != ".S8":
        form("STG.E" + suffix, 0x986, 0xC101100 | size << 9,
             "desc[{W}][{A}.64+{O}], {B}", arches=SM120)
