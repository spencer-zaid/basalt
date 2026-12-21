# Sharing weight reads between device and host

An expert can occupy a GPU slot and have a host copy ready for when prompt processing borrows that slot. The loader uses the existing staging buffer to fill both destinations. A worker queues the GPU copy, copies the same bytes into the host allocation, and waits for its CUDA event before reusing that staging slot. No additional weight storage survives the load.

The planner indexes earlier, unconverted device reads by file and offset. A host item can cover a sequence of these reads, including reads placed into different slots in the opposite order. Every byte must match a whole device item and each item can supply only one host destination. A gap, partial match, conversion, or previously assigned mirror leaves the host read intact. The progress bar counts both destinations. Post-read steps still see a complete host copy.

## Windows measurements

Fresh native processes on an RTX 5090, 600 W limit, Qwen4 Unbound NVFP4 on a PCIe 5 SSD, 21 December 2026. All 10,240 experts fit on the card. Both engines retained the same 9.24 GiB pinned host allocation. The control and candidate were linked from the same Release objects with only the loader replaced. The control used the loader from 01732bd7a. The candidate used the loader in the commit introducing this page.

| Build | SHA-256 of measured executable |
| --- | --- |
| A | 4BC908F0CD9B5E3BC6A84D7DF21BAF7C128B3408FC4570783EFB28513E451F2B |
| B | C08A74A6BCC572343E74770C31ECA4F3F7CFEDA6EC2169BFC9318BF9C0601905 |

Run each engine with the following arguments, replacing PACK with the installed pack path.

```text
--serve --model PACK --max-context 307200 --max-running 8 --spec 16 --kv nvfp4 --conversation-cache-mib 0 --conversation-cache-disk-mib 0 --vision --kv-resident 32768 --expert-cache 10240
```

Elapsed seconds from process launch to each native log marker, in run order, lease 100.

| Build | Load total announced | GPU share read | Host complement ready | READY |
| --- | ---: | ---: | ---: | ---: |
| A | 11.377 | 17.062 | 19.994 | 21.021 |
| B | 6.561 | 12.547 | 12.587 | 13.368 |
| B | 6.734 | 12.758 | 12.793 | 13.979 |
| A | 7.609 | 12.234 | 14.165 | 14.927 |

The placement interval from announcement to host readiness averaged 7.587 s on A and 6.043 s on B. The first control spent several extra seconds before placement and the host memory budget varied. Those differences make whole-startup savings uncertain. READY precedes server warmup and conversation restoration.

After READY each process received `GEN 32 temperature=0` followed by a space and 4,096 comma-separated token IDs given by `1000 + i % 200` starting at zero. The SHA-256 of the Python list representation of the 32 emitted token IDs was `d7e5a06b45848a06be8afe950d3b0b53fd95ee748c1d354f2bb8d9cfc03241aa` on every run. A Muse Glimmer Unbound NVFP4 control and candidate without the final two Qwen flags also agreed, digest `cbf0151c2a194e0aaad00fdbdd04625fff489b7bcf5d663af54a190a9965b940`. Muse reached READY in 7.706 and 8.140 seconds respectively. Its dense weights have no comparable expert duplication.

### Muse vision startup

Once the encoder's pinned buffer is allocated, the CPU reads and converts the vision tensors while the calling thread initializes streams, events and cuBLAS. The reader joins before stage returns, including on CUDA initialization failure. The payload is identical in size and lifetime. No vision work is postponed to the first request.

On Windows with the RTX 5090 and Muse Glimmer Unbound NVFP4, lease 140 compared the serial implementation (A, revision 6377b5015) with the concurrent reader (B) in BAAB ABBA order. Use the Muse flags and 4,096-token synthetic request above. Immediately after READY, encode a 112 by 112 RGB PNG with channel bytes (3*x + channel + y) modulo 256 using ENC, then submit the text request. All eight embedding records had SHA-256 prefix 7d58cac9f3922dc9 and all eight token lists had prefix cbf0151c2a194e0a.

| Trial | Planning to weight announcement (s) | Process to READY (s) |
| --- | ---: | ---: |
| B | 2.146 | 9.844 |
| A | 2.962 | 8.030 |
| A | 3.468 | 10.544 |
| B | 1.994 | 6.795 |
| A | 2.988 | 7.388 |
| B | 1.644 | 5.897 |
| B | 2.102 | 6.263 |
| A | 2.224 | 6.011 |

Planning averaged 2.91 seconds serial and 1.97 concurrent. Native READY averaged 7.99 and 7.20 seconds respectively. System contention varied. This comparison excludes HTTP launch, warmup, previous worker exit and conversation restore.
