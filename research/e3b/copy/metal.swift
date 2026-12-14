import Foundation
import Metal
let model=try JSONSerialization.jsonObject(with:Data(contentsOf:URL(fileURLWithPath:CommandLine.arguments[1]))) as! [String:Any]
let s=model["shared"] as! [String:Any]
func matrix(_ x:Any)->[Float]{return (x as! [[NSNumber]]).flatMap{$0.map{$0.floatValue}}}
func vector(_ x:Any)->[Float]{return (x as! [NSNumber]).map{$0.floatValue}}
let data=matrix(s["inputs"]!)+vector(s["input_mean"]!)+matrix(s["basis"]!)+vector(s["output_mean"]!)+matrix(model["weights"]!)+matrix(s["head"]!)
precondition(data.count==69888)
let device=MTLCreateSystemDefaultDevice()!
let code="""
#include <metal_stdlib>
using namespace metal;
kernel void evaluate(device const float* p [[buffer(0)]],device const int* input [[buffer(1)]],device int* result [[buffer(2)]],uint id [[thread_position_in_grid]]){
 float c[12];float h[896];
 for(int k=0;k<12;k++){float v=0;for(int j=0;j<896;j++)v+=p[24192+k*896+j]*(p[input[0]*896+j]-p[23296+j]);c[k]=v;}
 for(int j=0;j<896;j++){float v=p[34944+j];for(int k=0;k<12;k++)v+=c[k]*p[35840+k*896+j];h[j]=v;}
 float best=-INFINITY;int index=0;
 for(int k=0;k<26;k++){float v=0;for(int j=0;j<896;j++)v+=h[j]*p[46592+k*896+j];if(v>best){best=v;index=k;}}
 result[0]=index;
}
"""
let options=MTLCompileOptions();options.fastMathEnabled=false
let lib=try device.makeLibrary(source:code,options:options)
let pipeline=try device.makeComputePipelineState(function:lib.makeFunction(name:"evaluate")!)
let queue=device.makeCommandQueue()!
let db=data.withUnsafeBytes{device.makeBuffer(bytes:$0.baseAddress!,length:$0.count,options:.storageModeShared)!}
while let line=readLine(){
 let letter=try JSONSerialization.jsonObject(with:Data(line.utf8),options:.fragmentsAllowed) as! String
 precondition(letter.utf8.count==1 && letter.utf8.first!>=65 && letter.utf8.first!<=90)
 var index=Int32(letter.utf8.first!-65)
 let xb=device.makeBuffer(bytes:&index,length:4,options:.storageModeShared)!
 let yb=device.makeBuffer(length:4,options:.storageModeShared)!
 let cmd=queue.makeCommandBuffer()!;let enc=cmd.makeComputeCommandEncoder()!
 enc.setComputePipelineState(pipeline);enc.setBuffer(db,offset:0,index:0);enc.setBuffer(xb,offset:0,index:1);enc.setBuffer(yb,offset:0,index:2)
 enc.dispatchThreads(MTLSize(width:1,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:1,height:1,depth:1));enc.endEncoding();cmd.commit();cmd.waitUntilCompleted()
 precondition(cmd.status == .completed)
 let value=yb.contents().assumingMemoryBound(to:Int32.self).pointee
 let result:[String:Any]=["letter":String(UnicodeScalar(Int(value)+65)!),"device":device.name]
 let bytes=try JSONSerialization.data(withJSONObject:result,options:.sortedKeys);print(String(data:bytes,encoding:.utf8)!)
}
