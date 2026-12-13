"""Bounded typed F16/F32 dense products, independent of native kernel order.

Nominal arithmetic only. Optional NumPy acceleration widens serialized values
to float64; standard-library fsum remains available for bounded selections.
No gradients, optimizer, training, model execution or weight writes.
"""
import hashlib
import math
from pathlib import Path
import struct

from .provenance import source_stat

TYPES={'F16':('e',2),'F32':('f',4)}


def geometry(tensor):
    dims=tensor.get('dimensions',[]);dtype=tensor.get('type')
    if dtype not in TYPES or len(dims)!=2 or any(type(d) is not int or d<=0 for d in dims):
        raise ValueError('Use a dense F16/F32 matrix')
    width,rows=dims;size=TYPES[dtype][1]
    if (width>8192 or rows>262144 or width*rows*size>512*1024**2 or
        tensor.get('nbytes')!=width*rows*size or type(tensor.get('file_offset')) is not int or tensor['file_offset']<0):
        raise ValueError('Dense matrix exceeds typed geometry/byte bounds')
    return width,rows,size


def coefficient_offset(tensor,row,column):
    width,rows,size=geometry(tensor)
    if type(row) is not int or type(column) is not int or not 0<=row<rows or not 0<=column<width:
        raise ValueError('Coefficient index outside dense matrix')
    return tensor['file_offset']+size*(row*width+column)


def encode_coefficient(value,dtype):
    if dtype not in TYPES or type(value) not in (int,float) or not math.isfinite(value):
        raise ValueError('Use a finite F16/F32 coefficient')
    try:raw=struct.pack('<'+TYPES[dtype][0],value)
    except (OverflowError,struct.error) as exc:raise ValueError('Coefficient overflows declared dtype') from exc
    stored=struct.unpack('<'+TYPES[dtype][0],raw)[0]
    if not math.isfinite(stored):raise ValueError('Nonfinite stored coefficient')
    return raw,stored


def products(path,tensor,vectors,rows=None,engine='python'):
    """Read <=64KiB per block, return [vector][selected row] nominal dots."""
    width,total,size=geometry(tensor)
    if (not isinstance(vectors,list) or not 1<=len(vectors)<=32 or any(len(v)!=width for v in vectors) or
        not all(type(x) in (int,float) and math.isfinite(x) for v in vectors for x in v)):
        raise ValueError('Use1..32 finite vectors matching the dense width')
    indices=range(total) if rows is None else rows
    if (not isinstance(indices,(list,range)) or not indices or len(indices)>262144 or
        any(type(r) is not int or not 0<=r<total for r in indices) or
        (isinstance(indices,range) and indices.step<=0) or
        (not isinstance(indices,range) and indices!=sorted(set(indices)))):
        raise ValueError('Dense row selection must be sorted, unique and in bounds')
    terms=len(indices)*width*len(vectors)
    if len(indices)*len(vectors)>2_000_000:raise ValueError('Dense result exceeds2M scalar budget')
    if engine not in ('python','numpy'):raise ValueError('Choose python or numpy nominal arithmetic')
    if engine=='python' and terms>16_000_000:
        raise ValueError('Full dense products exceed Python work bound; use optional NumPy acceleration')
    if engine=='numpy':
        try:import numpy as np
        except ImportError as exc:raise ValueError('Install the optional numerics dependency for NumPy acceleration') from exc
        x=np.asarray(vectors,dtype=np.float64).T
    path=Path(path);stamp=source_stat(path);values=[[] for _ in vectors];digest=hashlib.sha256();read=0
    block_rows=max(1,min(64,65536//(width*size)));fmt=TYPES[tensor['type']][0]
    with path.open('rb') as f:
        for start in range(0,len(indices),block_rows):
            selected=indices[start:start+block_rows]
            if selected[-1]-selected[0]+1==len(selected):
                f.seek(coefficient_offset(tensor,selected[0],0));raw=f.read(len(selected)*width*size)
            else:
                chunks=[]
                for row in selected:
                    f.seek(coefficient_offset(tensor,row,0));chunks.append(f.read(width*size))
                raw=b''.join(chunks)
            if len(raw)!=len(selected)*width*size:raise ValueError('Truncated typed dense payload')
            digest.update(raw);read+=len(raw)
            if engine=='numpy':
                matrix=np.frombuffer(raw,dtype='<f2' if size==2 else '<f4').reshape(len(selected),width).astype(np.float64)
                if not np.isfinite(matrix).all():raise ValueError('Nonfinite dense coefficient')
                result=matrix@x
                if not np.isfinite(result).all():raise ValueError('Nonfinite dense nominal result')
                for i,row in enumerate(result.T):values[i].extend(row.tolist())
            else:
                matrix=struct.unpack('<'+str(len(raw)//size)+fmt,raw)
                if not all(math.isfinite(v) for v in matrix):raise ValueError('Nonfinite dense coefficient')
                for row in range(len(selected)):
                    a=matrix[row*width:(row+1)*width]
                    for v,result in zip(vectors,values):
                        value=math.fsum(w*x for w,x in zip(a,v))
                        if not math.isfinite(value):raise ValueError('Nonfinite dense nominal result')
                        result.append(value)
    if source_stat(path)!=stamp:raise ValueError('Dense source changed during numeric read')
    return values,{'dtype':tensor['type'],'width':width,'rows_evaluated':len(indices),'full_matrix_rows':total,
        'all_rows_evaluated':len(indices)==total,'raw_bytes_read':read,'max_read_block_bytes':block_rows*width*size,
        'selected_payload_sha256':digest.hexdigest(),'engine':engine,'nominal_arithmetic':'Decoded serialized weights and actual input values; kernel reduction order not emulated.'}
