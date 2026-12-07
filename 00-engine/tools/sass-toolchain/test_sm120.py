"""SM120 (Blackwell consumer) encoding vectors.

Every word here was produced by ptxas 13.3 (-arch=sm_120) from ordinary CUDA C
and read back with `nvdisasm -c -hex` / `nvdisasm -b SM120 -hex`. The test
requires an exact decode to the expected text and an exact re-encode to the same
16 bytes, so it fails if any field position, base word or operand convention
drifts.

Run: python3 test_sm120.py
"""
import unittest

from codec import Control, assemble, instructions
from hazards import audit


# (pc, low word, high word, expected text)
VECTORS = [
    (0x0000, 0x000000000000794D, 0x000fea0003800000, "EXIT"),
    (0x0010, 0x0000000000097919, 0x000e2e0000002100, "S2R R9, SR_TID.X"),
    (0x0000, 0x0000DF00FF017B82, 0x000FE20000000800, "LDC R1, c[0x0][0x37c]"),
    (0x0020, 0x0000E200FF047B82, 0x000E220000000A00, "LDC.64 R4, c[0x0][0x388]"),
    (0x0030, 0x00006B00FF0477AC, 0x000E6E0008000A00, "LDCU.64 UR4, c[0x0][0x358]"),
    (0x0320, 0x00007100FF0677AC, 0x000E2C0008000800, "LDCU UR6, c[0x0][0x388]"),
    (0x03F0, 0x0000000B000B7235, 0x001FCA00078E0000, "IADD R11, R0, R11"),
    (0x0410, 0x0000000902097235, 0x004FD800078E0000, "IADD R9, R2, R9"),
    (0x1090, 0x0000000700077248, 0x004FCA0007FE0100, "VIMNMX.S32 R7, R0, R7, !PT"),
    (0x10C0, 0x0000000007097248, 0x004FCA0003FE0100, "VIMNMX.S32 R9, R7, R0, PT"),
    (0x0520, 0x00000000000679C3, 0x000E220000002500, "S2UR UR6, SR_CTAID.X"),
    (0x0A70, 0x0000210400057816, 0x001FCA0000000005, "PRMT R5, R0, 0x2104, R5"),
    # Branch displacement: 4-byte units, lo[23:16] + hi[81:34].
    (0x0390, 0x0000000000240947, 0x000FEA0003800000, "BRA 0x430"),      # forward
    (0x0420, 0xFFFFFFFC00E88947, 0x000FEA000383FFFF, "BRA 0x3d0"),      # backward
    (0x00F0, 0xFFFFFFFC00FC7947, 0x000FC0000383FFFF, "BRA 0xf0"),       # self = end
]


class Sm120CodecTests(unittest.TestCase):
    def test_decode_vectors(self):
        for pc, lo, hi, text in VECTORS:
            with self.subTest(text=text, pc=hex(pc)):
                raw = lo.to_bytes(8, "little") + hi.to_bytes(8, "little")
                op, = instructions(raw, base=pc, arch="SM120")
                self.assertIn(text, op.text("SM120").split(" | ")[0])

    def test_byte_exact_roundtrip(self):
        for pc, lo, hi, text in VECTORS:
            with self.subTest(text=text, pc=hex(pc)):
                raw = lo.to_bytes(8, "little") + hi.to_bytes(8, "little")
                op, = instructions(raw, base=pc, arch="SM120")
                self.assertEqual(assemble(op.text("SM120"), base=pc, arch="SM120"), raw)

    def test_architecture_gate(self):
        # SM120 keeps most SM80x encodings, but the constant-bank MOV form is gone
        # (it becomes LDC) and BRA uses the new 4-byte-unit layout.
        raw = VECTORS[8][1].to_bytes(8, "little") + VECTORS[8][2].to_bytes(8, "little")
        with self.assertRaises(ValueError):
            list(instructions(raw, arch="SM70"))
        with self.assertRaises(ValueError):
            assemble("IMAD.MOV.U32 R1, RZ, RZ, c[0x0][0x160]", arch="SM120")
        with self.assertRaises(ValueError):
            assemble("LDC R1, c[0x0][0x160]", arch="SM86")

    def test_branch_alignment(self):
        # SM120 counts 4-byte units, so a target off the 4-byte grid must fail.
        with self.assertRaises(ValueError):
            assemble("BRA 0xa", base=0, arch="SM120")

    def test_uniform_register_zero(self):
        # URZ is 0xff in the 8-bit uniform field, not SM80x's 0x3f.
        text = "LDCU URZ, c[0x0][0x358]"
        raw = assemble(text, arch="SM120")
        op, = instructions(raw, arch="SM120")
        self.assertIn("URZ", op.text("SM120"))


class Sm120HazardTests(unittest.TestCase):
    """The SM120 model must fire on a real violation and stay quiet on a fixed one."""

    def findings(self, source):
        return {f.code for f in audit(list(instructions(assemble(source, arch="SM120"),
                                                        arch="SM120")), arch="SM120")}

    def test_late_read_detected(self):
        # A store reads its data when the memory pipe serves it, so overwriting the
        # register afterwards without waiting on the read barrier is a race.
        source = "STS [R2], R4 | rd=4 stall=2\nMOV R4, R5 | stall=1"
        self.assertIn("late-read", self.findings(source))

    def test_late_read_cleared_by_wait(self):
        # wait is a mask: bit 4 (0x10) waits on read barrier 4.
        source = "STS [R2], R4 | rd=4 stall=2\nMOV R4, R5 | wait=0x10 stall=1"
        self.assertNotIn("late-read", self.findings(source))

    def test_late_read_ignores_non_decoupled_writer(self):
        # Plain ALU instructions read at issue, so no barrier is required.
        source = "IADD3 R4, R6, R7, RZ | stall=1\nMOV R4, R5 | stall=1"
        self.assertNotIn("late-read", self.findings(source))

    def test_exclusive_predicates_do_not_race(self):
        source = ("@P0 STS [R2], R4 | rd=4 stall=2\n"
                  "@!P0 MOV R4, R5 | stall=1")
        self.assertNotIn("late-read", self.findings(source))

    def test_stall_zero_requires_yield_bit(self):
        # SM120 marks a stall-0 slot illegal unless the yield bit is set.
        self.assertIn("stall-yield", self.findings("NOP | stall=0 yield=0"))
        self.assertNotIn("stall-yield", self.findings("NOP | stall=0 yield=1"))

    def test_dependent_issue_fma_needs_four(self):
        early = "FFMA R2, R1, R2, R3 | stall=1\nFFMA R4, R2, R1, R2 | stall=1"
        ok = "FFMA R2, R1, R2, R3 | stall=4\nFFMA R4, R2, R1, R2 | stall=1"
        self.assertIn("dependent-issue", self.findings(early))
        self.assertNotIn("dependent-issue", self.findings(ok))

    def test_dependent_issue_alu_needs_five(self):
        early = "IADD3 R4, R1, R2, RZ | stall=4\nIADD3 R5, R4, R1, RZ | stall=1"
        ok = "IADD3 R4, R1, R2, RZ | stall=5\nIADD3 R5, R4, R1, RZ | stall=1"
        self.assertIn("dependent-issue", self.findings(early))
        self.assertNotIn("dependent-issue", self.findings(ok))

    def test_fixed_conversion_is_not_untracked(self):
        # ptxas schedules I2FP by fixed latency and sets no write barrier, so the
        # absence of a barrier is not a finding.
        self.assertNotIn("untracked-result",
                         self.findings("I2FP.F32.S32 R2, R1 | stall=4"))
        # MUFU stays variable latency and still needs one.
        self.assertIn("untracked-result", self.findings("MUFU.EX2 R2, R1 | wr=7"))

    def test_barrier_needs_two_cycles(self):
        # A scoreboard set is not visible for one more cycle on SM120.
        early = "LDG.E R2, [R4.64] | wr=1 stall=1\nMOV R5, R2 | wait=2 stall=1"
        ok = "LDG.E R2, [R4.64] | wr=1 stall=2\nMOV R5, R2 | wait=2 stall=1"
        self.assertIn("barrier-latency", self.findings(early))
        self.assertNotIn("barrier-latency", self.findings(ok))

    def test_read_barrier_latency(self):
        early = "STS [R2], R4 | rd=3 stall=1\nMOV R5, RZ | wait=8 stall=1"
        ok = "STS [R2], R4 | rd=3 stall=2\nMOV R5, RZ | wait=8 stall=1"
        self.assertIn("barrier-latency", self.findings(early))
        self.assertNotIn("barrier-latency", self.findings(ok))


if __name__ == "__main__":
    unittest.main(verbosity=2)
