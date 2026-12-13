"""Map live decoded weight rows to cached GGUF directory entries, without payload reads."""
from pathlib import Path
import threading

from .provenance import source_stat
from .reader import GGUF


class WeightDirectory:
    def __init__(self):
        self.entries={};self.lock=threading.RLock()

    def remember(self,source,model):
        source=Path(source).resolve(strict=True)
        if model.tensor_count>4096:return
        tensors={t["name"]:t for offset in range(0,model.tensor_count,1000)
                 for t in model.tensors(offset=offset,limit=1000)["items"]}
        with self.lock:
            self.entries[str(source)]={"stat":source_stat(source),"size_bytes":source.stat().st_size,"tensors":tensors}
            while len(self.entries)>8:self.entries.pop(next(iter(self.entries)))

    def locate(self,run,view,allowed_file):
        if view.get("status")!="observed":
            return {"status":"not_executed","tensor":view["weight_name"],"original_expert_id":view.get("original_expert_id"),
                    "reason":"requested expert was not routed on the selected token row; no weight or input values were read"}
        files=run.get("source_files",[])+run.get("adapter_files",[])
        if len(files)>8:return {"status":"not_mapped","reason":"more than eight source files; live values remain available"}
        for entry in files:
            source=allowed_file(entry["path"])
            if source_stat(source)!=entry.get("stat") or source.stat().st_size!=entry["size_bytes"]:
                raise ValueError("Weight source changed since model loading")
            key=str(source)
            with self.lock:cached=self.entries.get(key)
            if not cached or cached["stat"]!=entry["stat"]:
                with GGUF(source) as model:self.remember(source,model)
                with self.lock:cached=self.entries.get(key)
            if not cached:continue
            if cached["stat"]!=entry["stat"]:raise ValueError("Weight source changed during directory inspection")
            tensor=cached["tensors"].get(view["weight_name"])
            if tensor is None:continue
            shape=tensor["dimensions"]+[1]*(4-len(tensor["dimensions"]))
            if (shape!=view["weight_shape"] or tensor["type"].lower()!=view["weight_type"].lower() or not tensor["layout_valid"]):
                return {"status":"runtime_tensor_not_direct_file_view","source":key,"tensor":tensor["name"],
                        "reason":"live type or shape differs; do not patch this file using live offsets"}
            row_bytes=shape[0]//tensor["block_size"]*tensor["type_size"]
            expert=view.get("matrix_expert_id") or 0
            if not 0<=expert<shape[2]:raise ValueError("Live matrix expert is outside the GGUF layout")
            rows=[]
            for row in view.get("rows",[]):
                offset=tensor["file_offset"]+(expert*shape[1]+row["output_channel"])*row_bytes
                first=view["column_start"]//tensor["block_size"]
                end=(view["column_start"]+view["column_count"]+tensor["block_size"]-1)//tensor["block_size"]
                rows.append({"output_channel":row["output_channel"],"row_file_offset":offset,
                             "tile_quant_block_offset":offset+first*tensor["type_size"],
                             "tile_quant_block_bytes":(end-first)*tensor["type_size"],
                             "first_scalar_in_quant_block":view["column_start"]%tensor["block_size"]})
            return {"status":"mapped","source":key,"source_stat":entry["stat"],"tensor":tensor["name"],
                    "tensor_file_offset":tensor["file_offset"],"matrix_expert_id":view.get("matrix_expert_id"),
                    "row_bytes":row_bytes,"rows":rows,"payload_bytes_read":0,
                    "scope":"GGUF directory only. Live values come from the paused backend. Quantized scalars share an encoded block; offsets are not individual writable float addresses."}
        return {"status":"not_mapped","reason":"live tensor name is not in the bounded source directory cache"}
