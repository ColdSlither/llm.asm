# SM86 / SM89 / SM120 SASS toolchain

Assemble readable kernel source into little-endian 16-byte instructions, disassemble raw code back to editable source, and audit its scheduling on the CPU. The assembler and disassembler use Python 3 and the standard library. The encoding table covers the project's phase 07 and 08 kernels, with 115 operand forms on Ampere and four additional FP8 QMMA forms on Ada. Unsupported encodings produce an error at their byte offset.

## Use

Run these commands from this directory. The sample computes one output per thread and reproduces the phase 07 hello kernel through its EXIT instruction.

```sh
python3 -B sass.py asm hello.sass -o /tmp/hello.bin
python3 -B sass.py dis /tmp/hello.bin
python3 -B sass.py verify /tmp/hello.bin
python3 -B sass.py verify ../07-gpu-sass ../08-qwen35-moe --json
```

The directory scan reads `.o` and `.bin` files recursively. For NASM host objects it uses GNU `nm` and `objcopy` to identify the SASS symbols and extract only the corresponding part of `.rodata`. It counts host-only objects separately. A raw file has one unnamed image entry, so its audit considers every instruction a potential control-flow entry. An object with symbols is analyzed from each kernel's own entry, with branches constrained to its extent.

Use `--arch SM89` on each command for Ada. The default is `SM86`. The Ada forms include the four E4M3/E5M2 input pairs for `QMMA.16832.F32`, with FP32 accumulation. The test suite includes a machine word emitted by CUDA 12.8 `ptxas -arch=sm_89`. [NVIDIA PTX instruction reference](https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-instructions-mma)

# SM120

SM120 shares most encodings with SM80x, which is why the existing table mostly carries over. Verified against NVIDIA's own decoder: **115 of 116 SM86 forms are still accepted by `nvdisasm -b SM120`**. The one exception is the constant-bank `IMAD.MOV.U32` form, which Blackwell rejects; it becomes `LDC`.

What actually differs, all proven from `ptxas 13.3 -arch=sm_120` output and the pack's own bytes:

- Branch displacement counts **4-byte units** in two ranges, `lo[23:16]` plus `hi[81:34]` (see `Target120`). The end-of-kernel self branch is that form at -1.
- Uniform registers are **8 bits**, so `URZ` is `0xff` rather than `0x3f`. That changes the zero-descriptor constant on `LDG`/`STG` and the width of every `UR` operand.
- Constant-bank access is `LDC`/`LDCU`, not an ALU instruction with a `c[]` operand. `LDCU` scales its offset by 8, not 4.
- `IMNMX` became `VIMNMX.S32` (`0x848`), `IADD3` has a two-operand `IADD` sibling, and `I2IP`'s `.SAT` moved from `hi[12]` to `hi[10]`.
- `BAR.SYNC` carries `DEFER_BLOCKING` (`hi` bit 16); `CCTL.IVALL` has a different bit pattern than Volta's.
- `LDG`/`STG` may name a descriptor: `desc[URn]`, index in `lo[39:32]` for loads and `hi[7:0]` for stores.

Result: the full dense pack decodes and re-assembles byte-exactly, **62 kernels, 16,864 slots, zero unknown encodings, zero errors**, and `make verify-sass TARGET=nvidia-gb20x` exits 0.

Against raw `ptxas` output the table covers 260 of 280 slots in a test kernel. The remaining 20 are compiler-only variants the pack never emits: `LEA`, uniform-operand `ISETP`/`SHF`/`IMAD`, `BSSY`/`BSYNC.RECONVERGENT`, and `F2I.TRUNC`.

## SM120 hazard model

`hazards.py` now knows the architecture. With `--arch SM120` it adds three checks:

- **Late reads.** Memory, `SHFL`, `MUFU`, the conversions, `LDC` and atomics read their sources when their pipe serves them, not at issue. A later write to one of those registers must first wait on the reader's read barrier (or its write barrier, which retires after the read). Reported as `late-read`. Guards are respected: reads and writes under opposite polarities of one predicate never collide, and redefining a predicate retires its guard.
- **Barrier latency.** A scoreboard set is not visible for one more cycle, so a wait on barrier *b* must come at least 2 issue cycles after *b* was set. The pack's `SASS_STALL` macro enforces this when emitting; this check verifies it on the bytes. Reported as `barrier-latency`.
- **Stall 0.** A slot with a zero stall is illegal on SM120 unless the yield bit is set. Reported as `stall-yield`.

Validated both ways: it fires on `STS [R2], R4 | rd=4` followed by `MOV R4, R5` with no wait, clears when the writer adds `wait=0x10`, ignores non-decoupled writers, flags a barrier wait one cycle after the set and clears it at two, and reports **zero findings of every SM120 class** on the full 16,864-slot pack and on 280 slots of `ptxas 13.3` output. The pack result matches the independent `audit_sass.py --sm120`. Eight hazard tests pin that behaviour.

**The 400 `untracked-result` sites were false positives.** All 400 were `F2FP.PACK_AB` (210), `I2FP.F32.S32` (126) and `I2IP.S8.S32.SAT` (64), that is, fixed-latency conversions. ptxas arms no write barrier on them either: its own `I2FP.F32.S32` is emitted with `wr=7` and `stall=4` on both sm_86 and sm_120. They are scheduled by latency, not by scoreboard. Fixed-latency conversions are now classed `XU_FIXED` and excluded from `untracked-result`; only genuinely variable pipes (MUFU, SHFL, memory, F2I) still require a barrier.

What replaces it is the check that actually matters:

- **Dependent issue.** A fixed-latency result must not be consumed too soon. Latencies follow the porting table: FMA->FMA 4, ALU->ALU 5 on SM120, mixed FMA/ALU 5, `IMAD.WIDE` into a memory address 5. Reported as `dependent-issue`, first miss per register.

Result on the pack: **zero `dependent-issue`**, so the hand scheduling holds up under the table, and warnings fall from 472 to 72 (`scoreboard-WAW` 70, `tensor-latency` 2) with 324 `register-bank` notes and 0 errors. Tests pin both directions: an FFMA consumed 1 cycle later is flagged and cleared at 4; an ALU chain is flagged at 4 and cleared at 5; `I2FP` without a barrier is clean while `MUFU` without one is still flagged.

`test_sm120.py` holds the captured vectors. Each must decode to the expected text and re-encode to the same 16 bytes.

## Source format

Write one instruction per line. A label names the current instruction address. `//` starts a comment. The assembler accepts NVIDIA-style operands, the two-operand `MOV` alias, predicate guards, byte addresses, decimal FP32 immediates, and hex FP32 bit patterns. Disassembly renders floating-point immediates in hex to preserve NaN payloads and signed zero. Branches use signed 50-bit byte displacements from the next instruction. Constant-bank addresses must be four-byte aligned.

```text
loop: LDG.E R8, [R2.64+0x10] | wr=1 stall=2
      MUFU.RSQ R10, R8        | wait=2 wr=0 stall=4
      FMUL R12, R10, 0.5      | wait=1 stall=4
      @P0 BRA loop            | stall=5
      EXIT                    | stall=5
```

| Schedule field | Accepted values | Default |
| --- | --- | --- |
| `stall` | 0–15 encoded stall cycles | 1 |
| `yield` | 1 requests yield, 0 sets the hardware no-yield bit | 0 |
| `wr`, `rd` | 0–5 are scoreboards, 6 is reserved, 7 or `-` means unused | 7 |
| `wait` | Six-bit mask, bit *i* waits on scoreboard *i* | 0 |
| `reuse` | Four-bit encoded operand-reuse mask | 0 |

Scheduling fields are explicit. An omitted field takes its default. The assembler preserves encodable reserved combinations so the verifier can diagnose the original bytes.

## Audit and differential checks

The verifier follows direct branches, conditional fallthrough and loop backedges to a fixed point. At joins it retains obligations from both predecessors. It applies the wait mask before checking the current instruction. Operand tracking includes vector loads/stores, 64-bit address pairs, predicate operands and matrix fragments.

| Level | Checks |
| --- | --- |
| Error | Project stall/yield rule, reserved barrier index, invalid register bundle, branch crossing a kernel boundary, or XU/SFU write-barrier reassignment before a wait |
| Warning | Possible reads or overwrites before scoreboard completion, untracked variable-latency results, simultaneous use of a read/write barrier, or early consumption of a tensor result |
| Note | Potential register-bank contention when three distinct scalar ALU sources have the same parity |

The latency check uses the project's 24-cycle tensor issue-window estimate, permits accumulator forwarding and accounts for explicit stalls. The bank check uses a two-bank, two-read-port estimate. Actual operand-cache hits, hardware stalls and correlations between predicates can reduce these advisory counts. A static finding identifies a scheduling site. Measuring its effect on numerical results or throughput requires execution.

Pass `--nvdisasm /path/to/nvdisasm` for an independent check. For every slot, the verifier checks NVIDIA's offset and two hex words against the input, encodes the operands from NVIDIA's instruction text, and requires exact byte equality. It imports the schedule from the binary because the listing omits those fields. Separately it disassembles and reassembles the complete image with its own text codec. The tests include golden schedule words, backward branches and deliberately hazardous programs.

The CLI exits 0 after a completed audit with zero errors, 1 for audit findings at error severity, and 2 for malformed inputs, external tool failures or an empty inventory. Warnings and notes are available in either successful or failing audits. `--json` emits every finding with its kernel and byte offset, followed by totals.

## Reproduce on Linux

Use NASM, GNU binutils and NVIDIA `nvdisasm` with SM89 support. The helper assembles the three engine targets and the auxiliary hello and loader objects in a new output directory. It runs the unit suite, then checks both architectures and writes separate JSONL reports. All verification runs on the CPU.

```sh
NVDISASM=/usr/local/cuda/bin/nvdisasm python3 -B -m unittest -v
NVDISASM=/usr/local/cuda/bin/nvdisasm sh verify_repo.sh .. /path/to/new-output-directory
```

## Rig results

At base `97b9944`, all **14 tests passed**. CUDA 12.8.90 `nvdisasm -hex -b SM86` and `-b SM89` each agreed on all **29,958 instruction slots / 479,328 bytes**. All four SASS-bearing objects and 17 host-only objects were accounted for. Kernel counts include the copy of the Q4_K suite linked into the main engine.

| Object | Kernel entries | Instructions | Bytes checked | Error sites |
| --- | ---: | ---: | ---: | ---: |
| 07 integrated kernels | 58 | 13,760 | 220,160 | 0 |
| 07 hello | 1 | 17 | 272 | 0 |
| 07 standalone Q4_K | 11 | 2,944 | 47,104 | 0 |
| 08 Qwen3.5 | 71 | 13,237 | 211,792 | 61 |

Each architecture produced 61 error sites, 942 warnings and 410 bank-contention notes. All 61 errors are phase 08 XU/SFU barrier-reuse findings. The first example in each kernel is an adjacent pair of producers with the same write barrier and a zero wait mask on the second instruction.

| Kernel | Sites | First two producer offsets in the object image | Operation | Write barrier |
| --- | ---: | --- | --- | --- |
| `k_moe_grouped_q4k_hmma` | 6 | `0x2c4e0`, `0x2c4f0` | MUFU.EX2 | 3 |
| `k_moe_bucket_p3_scatter` | 1 | `0x31510`, `0x31520` | POPC | 2 |
| `k_attn_gate_256_prefill` | 54 | `0x324f0`, `0x32500` | MUFU.EX2 | 3 |

The full findings and build log are on the rig under `/mnt/nvme2/scratch/13-sass-toolchain/20261201T151222Z/` in `verified/SM86.jsonl`, `verified/SM89.jsonl` and `verification.log`.
