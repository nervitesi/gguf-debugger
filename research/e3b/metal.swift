import Foundation
import Metal
let modelURL=URL(fileURLWithPath:CommandLine.arguments[1])
let model=try JSONSerialization.jsonObject(with:Data(contentsOf:modelURL)) as! [String:Any]
let weights=(model["coefficients"] as! [NSNumber]).map{$0.floatValue}
precondition(weights.count==6)
let device=MTLCreateSystemDefaultDevice()!
let source="""
#include <metal_stdlib>
using namespace metal;
kernel void evaluate(device const float* w [[buffer(0)]],device const float* x [[buffer(1)]],device float* y [[buffer(2)]],uint id [[thread_position_in_grid]]) {
 float a=x[0],b=x[1];
 y[0]=w[0]+w[1]*a+w[2]*b+w[3]*a*a+w[4]*a*b+w[5]*b*b;
}
"""
let options=MTLCompileOptions();options.fastMathEnabled=false
let library=try device.makeLibrary(source:source,options:options)
let pipeline=try device.makeComputePipelineState(function:library.makeFunction(name:"evaluate")!)
let queue=device.makeCommandQueue()!
let wb=weights.withUnsafeBytes{device.makeBuffer(bytes:$0.baseAddress!,length:$0.count,options:.storageModeShared)!}
while let line=readLine(){
 let numbers=try JSONSerialization.jsonObject(with:Data(line.utf8)) as! [NSNumber]
 precondition(numbers.count==2)
 for n in numbers {precondition(String(cString:n.objCType) != "c" && n.doubleValue==Double(n.intValue) && n.intValue>=0 && n.intValue<=9)}
 let x=numbers.map{$0.floatValue}
 let xb=x.withUnsafeBytes{device.makeBuffer(bytes:$0.baseAddress!,length:$0.count,options:.storageModeShared)!}
 let yb=device.makeBuffer(length:4,options:.storageModeShared)!
 let command=queue.makeCommandBuffer()!;let encoder=command.makeComputeCommandEncoder()!
 encoder.setComputePipelineState(pipeline);encoder.setBuffer(wb,offset:0,index:0);encoder.setBuffer(xb,offset:0,index:1);encoder.setBuffer(yb,offset:0,index:2)
 encoder.dispatchThreads(MTLSize(width:1,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:1,height:1,depth:1))
 encoder.endEncoding();command.commit();command.waitUntilCompleted()
 precondition(command.status == .completed)
 let value=yb.contents().assumingMemoryBound(to:Float.self).pointee
 let result:[String:Any]=["value":Int(value.rounded()),"raw":Double(value),"device":device.name]
 let bytes=try JSONSerialization.data(withJSONObject:result,options:.sortedKeys)
 print(String(data:bytes,encoding:.utf8)!)
}
