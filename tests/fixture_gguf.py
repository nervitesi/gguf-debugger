"""Independent, tiny GGUF v3 fixtures; no dependency on the reader under test."""

from dataclasses import dataclass, replace
from pathlib import Path
import struct
from math import prod


UINT16, UINT32, FLOAT32, BOOL, STRING, ARRAY, INT32 = 2, 4, 6, 7, 8, 9, 5


def string(value):
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def value_bytes(kind, value):
    formats = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i",
               6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    if kind in formats:
        return struct.pack("<" + formats[kind], value)
    if kind == STRING:
        return string(value)
    if kind == ARRAY:
        element_kind, elements = value
        return (struct.pack("<IQ", element_kind, len(elements))
                + b"".join(value_bytes(element_kind, item) for item in elements))
    raise ValueError("Unsupported fixture metadata kind")


@dataclass(frozen=True)
class Tensor:
    name: str
    shape: tuple
    kind: int
    payload: bytes


@dataclass(frozen=True)
class Fixture:
    data: bytes
    data_offset: int
    offsets: dict
    offset_fields: dict

    def write(self, path):
        Path(path).write_bytes(self.data)
        return Path(path)


def make_gguf(tensors, metadata=None, alignment=32):
    if metadata is None:
        metadata = [
            ("general.name", STRING, "GGUF debugger test fixture"),
            ("general.alignment", UINT32, alignment),
        ]
    head = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(metadata))
    meta = b"".join(string(key) + struct.pack("<I", kind) + value_bytes(kind, val)
                    for key, kind, val in metadata)
    index = bytearray()
    payload = bytearray()
    offsets = {}
    offset_fields = {}
    for tensor in tensors:
        relative = (len(payload) + alignment - 1) // alignment * alignment
        payload.extend(b"\0" * (relative - len(payload)))
        offsets[tensor.name] = relative
        index.extend(string(tensor.name))
        index.extend(struct.pack("<I", len(tensor.shape)))
        for dimension in tensor.shape:
            index.extend(struct.pack("<Q", dimension))
        index.extend(struct.pack("<I", tensor.kind))
        offset_fields[tensor.name] = len(head) + len(meta) + len(index)
        index.extend(struct.pack("<Q", relative))
        payload.extend(tensor.payload)
    prefix = head + meta + bytes(index)
    data_offset = (len(prefix) + alignment - 1) // alignment * alignment
    result = prefix + b"\0" * (data_offset - len(prefix)) + bytes(payload)
    return Fixture(result, data_offset,
                   {name: data_offset + off for name, off in offsets.items()},
                   offset_fields)


F32_VALUES = (0.5, -1.0, 0.25, 0.125, 0.75, -0.5)
# Q4_0: fp16 scale followed by 16 bytes, each containing two 4-bit codes.
Q4_BLOCK = struct.pack("<e", 0.5) + bytes(i | ((15 - i) << 4) for i in range(16))


def small_fixture():
    return make_gguf([
        Tensor("dense.weight", (3, 2), 0, struct.pack("<6f", *F32_VALUES)),
        Tensor("blk.0.attn_q.weight", (32,), 2, Q4_BLOCK),
    ], [
        ("general.name", STRING, "Test italiano: città"),
        ("general.alignment", UINT32, 32),
        ("tokenizer.ggml.tokens", ARRAY, (STRING, [f"token_{i}" for i in range(24)])),
    ])


def _tiny_decoder(arch, description, width=32):
    vocab = ["<unk>", "<s>", "</s>", "▁"] + [f"<0x{i:02X}>" for i in range(256)]
    metadata = [
        ("general.architecture", STRING, arch),
        ("general.name", STRING, description),
        ("general.file_type", UINT32, 0),
        ("general.alignment", UINT32, 32),
        ("llama.context_length", UINT32, 128),
        ("llama.embedding_length", UINT32, width),
        ("llama.block_count", UINT32, 1),
        ("llama.feed_forward_length", UINT32, 64),
        ("llama.attention.head_count", UINT32, 4),
        ("llama.attention.head_count_kv", UINT32, 4),
        ("llama.attention.layer_norm_rms_epsilon", FLOAT32, 1e-5),
        ("llama.rope.dimension_count", UINT32, width // 4),
        ("llama.rope.freq_base", FLOAT32, 10000.0),
        ("tokenizer.ggml.model", STRING, "llama"),
        ("tokenizer.ggml.tokens", ARRAY, (STRING, vocab)),
        ("tokenizer.ggml.scores", ARRAY, (FLOAT32, [0.0] * len(vocab))),
        ("tokenizer.ggml.token_type", ARRAY, (INT32, [2, 3, 3, 1] + [6] * 256)),
        ("tokenizer.ggml.unknown_token_id", UINT32, 0),
        ("tokenizer.ggml.bos_token_id", UINT32, 1),
        ("tokenizer.ggml.eos_token_id", UINT32, 2),
        ("tokenizer.ggml.add_bos_token", BOOL, True),
        ("tokenizer.ggml.add_eos_token", BOOL, False),
    ]
    metadata = [(key.replace("llama.", f"{arch}.", 1), kind, value) for key, kind, value in metadata]
    tensors = [
        _zeros("token_embd.weight", (width, len(vocab))),
        Tensor("output_norm.weight", (width,), 0, struct.pack(f"<{width}f", *([1.0] * width))),
        _zeros("output.weight", (width, len(vocab))),
        Tensor("blk.0.attn_norm.weight", (width,), 0, struct.pack(f"<{width}f", *([1.0] * width))),
        _zeros("blk.0.attn_q.weight", (width, width)),
        _zeros("blk.0.attn_k.weight", (width, width)),
        _zeros("blk.0.attn_v.weight", (width, width)),
        _zeros("blk.0.attn_output.weight", (width, width)),
        Tensor("blk.0.ffn_norm.weight", (width,), 0, struct.pack(f"<{width}f", *([1.0] * width))),
    ]
    return tensors, metadata


def _zeros(name, shape):
    return Tensor(name, shape, 0, b"\0" * (prod(shape) * 4))


def _tiny_llama():
    tensors, metadata = _tiny_decoder("llama", "Synthetic untrained Llama for debugger smoke test")
    tensors += [
        _zeros("blk.0.ffn_gate.weight", (32, 64)),
        _zeros("blk.0.ffn_up.weight", (32, 64)),
        _zeros("blk.0.ffn_down.weight", (64, 32)),
    ]
    return tensors, metadata


def write_tiny_llama(path):
    """Loadable 1-block Llama, deliberately untrained; native smoke tests only."""
    tensors, metadata = _tiny_llama()
    return make_gguf(tensors, metadata).write(path)


def write_tiny_split_llama(directory):
    """Two GGUF files with the same tensors as the untrained Llama fixture."""
    tensors, metadata = _tiny_llama()
    split = [("split.count", UINT16, 2), ("split.tensors.count", INT32, len(tensors))]
    first = make_gguf(tensors[:6], metadata + split + [("split.no", UINT16, 0)])
    second = make_gguf(tensors[6:], split + [("split.no", UINT16, 1)])
    return (first.write(directory / "model-00001-of-00002.gguf"),
            second.write(directory / "model-00002-of-00002.gguf"))


def write_tiny_qwen2(path):
    """Two untrained blocks with distinguishable FFN payloads."""
    tensors, metadata = _tiny_decoder("qwen2", "Synthetic two-block Qwen2 for rewrite tests")
    metadata = [(key, kind, 2 if key == "qwen2.block_count" else value) for key, kind, value in metadata]
    tensors += [
        _zeros("blk.0.ffn_gate.weight", (32, 64)),
        _zeros("blk.0.ffn_up.weight", (32, 64)),
        Tensor("blk.0.ffn_down.weight", (64, 32), 0, struct.pack("<f", 1) * (64 * 32)),
    ]
    tensors += [replace(tensor, name=tensor.name.replace("blk.0.", "blk.1.", 1))
                for tensor in tensors if tensor.name.startswith("blk.0.")]
    tensors[-1] = replace(tensors[-1], payload=struct.pack("<f", 2) * (64 * 32))
    return make_gguf(tensors, metadata).write(path)


def write_tiny_moe(path, nonzero_ffn=False, nonzero_attention=False, experts_used=1, layers=1, vary_embeddings=False, expert_scale=None):
    """Loadable untrained Qwen2MoE with deterministic routing preferences."""
    tensors, metadata = _tiny_decoder("qwen2moe", "Synthetic untrained Qwen2MoE for routing tests")
    metadata += [
        ("qwen2moe.expert_count", UINT32, 3),
        ("qwen2moe.expert_used_count", UINT32, experts_used),
        ("qwen2moe.expert_feed_forward_length", UINT32, 32),
        ("qwen2moe.expert_shared_feed_forward_length", UINT32, 32),
    ]
    if expert_scale is not None:
        metadata.append(("qwen2moe.expert_weights_scale", FLOAT32, expert_scale))
    embd = struct.pack("<32f", 1, *([0] * 31))
    tensors[0] = Tensor("token_embd.weight", (32, 260), 0, embd * 260)
    if vary_embeddings:
        values=[1+(token%7)*.02 if d==0 else (((token*(d+1)+d)%19)-9)*.02
                for token in range(260) for d in range(32)]
        tensors[0]=Tensor("token_embd.weight",(32,260),0,struct.pack(f"<{len(values)}f",*values))
    tensors += [
        Tensor("blk.0.ffn_gate_inp.weight", (32, 3), 0, b"\0" * 256 + embd),
        _zeros("blk.0.ffn_gate_exps.weight", (32, 32, 3)),
        _zeros("blk.0.ffn_up_exps.weight", (32, 32, 3)),
        _zeros("blk.0.ffn_down_exps.weight", (32, 32, 3)),
        _zeros("blk.0.ffn_gate_inp_shexp.weight", (32,)),
        _zeros("blk.0.ffn_gate_shexp.weight", (32, 32)),
        _zeros("blk.0.ffn_up_shexp.weight", (32, 32)),
        _zeros("blk.0.ffn_down_shexp.weight", (32, 32)),
    ]
    if nonzero_ffn:
        # Nontrivial deterministic FFN values for connected replay/intervention tests.
        # Keep the router's explicit expert-2 preference and the normalization intact.
        tensors = [replace(t, payload=struct.pack(f"<{prod(t.shape)}f",
                    *((((i + n) % 17) - 8) * .01 for i in range(prod(t.shape)))))
                   if t.name.startswith("blk.0.ffn_") and
                      ("exps.weight" in t.name or "shexp.weight" in t.name) else t
                   for n, t in enumerate(tensors)]
    if nonzero_attention:
        tensors = [replace(t, payload=struct.pack(f"<{prod(t.shape)}f",
                    *((((i * 7 + n) % 19) - 9) * .003 for i in range(prod(t.shape)))))
                   if t.name == "output.weight" or t.name.startswith("blk.0.attn_") and "norm" not in t.name
                   else t for n, t in enumerate(tensors)]
    if experts_used > 1:
        tensors = [replace(t, payload=struct.pack("<32f", .5, *([0]*31)) + bytes(128) + embd)
                   if t.name == "blk.0.ffn_gate_inp.weight" else t for t in tensors]
    metadata = [(key, kind, layers if key == "qwen2moe.block_count" else value) for key, kind, value in metadata]
    block = [t for t in tensors if t.name.startswith("blk.0.")]
    for layer in range(1, layers):
        tensors += [replace(t, name=t.name.replace("blk.0.", f"blk.{layer}.", 1),
                            payload=embd+struct.pack("<32f", .5, *([0]*31))+bytes(128)
                            if t.name == "blk.0.ffn_gate_inp.weight" else t.payload)
                    for t in block]
    return make_gguf(tensors, metadata).write(path)


def write_quantized_live_moe(path, kind="q3_K"):
    """Small loadable MoE with full quantization blocks and nonzero logits.

    The known gate rows are constant, with distinct FP16 scales by row/expert.
    Q3_K exercises the live Q8_K reference; Q4_0 can exercise CPU_REPACK.
    """
    if kind not in ("q3_K", "q4_0"):
        raise ValueError("Unsupported quantized live fixture")
    width, hidden, experts = 256, 32, 3
    tensors, metadata = _tiny_decoder("qwen2moe", "Synthetic quantized live-inspection MoE", width)
    metadata += [("qwen2moe.expert_count", UINT32, experts),
                 ("qwen2moe.expert_used_count", UINT32, 2),
                 ("qwen2moe.expert_feed_forward_length", UINT32, hidden),
                 ("qwen2moe.expert_shared_feed_forward_length", UINT32, hidden)]
    def packed(values):
        return struct.pack(f"<{len(values)}f", *values)
    embedding = [1+(token % 7)*.02 if d == 0 else (((token*(d+1)+d) % 19)-9)*.02
                 for token in range(260) for d in range(width)]
    tensors[0] = Tensor("token_embd.weight", (width, 260), 0, packed(embedding))
    tensors[2] = Tensor("output.weight", (width, 260), 0,
                        packed([((i*7 % 23)-11)*.003 for i in range(width*260)]))
    router = packed([.5]+[0]*(width-1) + [0]*width + [1]+[0]*(width-1))
    gate = bytearray()
    for expert in range(experts):
        for row in range(hidden):
            delta = struct.pack("<e", (1+(expert+row) % 4)/1024)
            if kind == "q3_K":
                # q=2, group scale=1, hence decoded coefficients 2*delta.
                gate.extend(bytes([255])*32 + bytes([170])*64 + bytes([17])*8 + bytes([170])*4 + delta)
            else:
                gate.extend((delta+bytes([170])*16)*8)
    tensors += [Tensor("blk.0.ffn_gate_inp.weight", (width, experts), 0, router),
                Tensor("blk.0.ffn_gate_exps.weight", (width, hidden, experts), 11 if kind == "q3_K" else 2, bytes(gate)),
                Tensor("blk.0.ffn_up_exps.weight", (width, hidden, experts), 0,
                       packed([((i % 17)-8)*.003 for i in range(width*hidden*experts)])),
                Tensor("blk.0.ffn_down_exps.weight", (hidden, width, experts), 0,
                       packed([((i % 13)-6)*.004 for i in range(hidden*width*experts)])),
                # The pinned upstream sigmoid is silu(x)/x: zero would make this
                # untrained fixture produce 0/0, independently of observation.
                Tensor("blk.0.ffn_gate_inp_shexp.weight", (width,), 0, packed([.25]+[0]*(width-1))),
                _zeros("blk.0.ffn_gate_shexp.weight", (width, hidden)),
                _zeros("blk.0.ffn_up_shexp.weight", (width, hidden)),
                _zeros("blk.0.ffn_down_shexp.weight", (hidden, width))]
    return make_gguf(tensors, metadata).write(path)
