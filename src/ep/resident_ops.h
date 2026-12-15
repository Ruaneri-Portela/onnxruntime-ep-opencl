#pragma once

#include "onnxruntime_cxx_api.h"
#include "opencl_ep/opencl_runtime.h"
#include <algorithm>
#include <memory>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace opencl_ep {
inline size_t tensor_element_size(ONNXTensorElementDataType type) {
  switch (type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32:
      return 4;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:
      return 8;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:
      return 1;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
      return 2;
    default:
      throw std::runtime_error("Unsupported resident tensor element type");
  }
}

// Static, single-output kernels. Input slots refer to distinct partition inputs;
// repeated initializers (notably initial_h and initial_c) share one slot.
struct ResidentOp {
  std::string source;
  std::string prepare;
  std::vector<size_t> slots;
  std::vector<int64_t> shape;
  size_t global{}, local{};
  // Packed LSTM workspace in float4 vectors; zero uses the batch-1 default.
  size_t workspace_vectors{};

  void run(const DeviceInfo& device, Ort::KernelContext& ctx) const {
    if (ctx.GetOutputCount() != 1) throw std::runtime_error("Expected one live output");
    std::vector<cl_mem> args;
    // ORT can hand host tensors to an EP kernel at graph boundaries; stage
    // them in resident buffers for the duration of the dispatch.
    std::vector<std::unique_ptr<_cl_mem, decltype(&release_resident_buffer)>>
        staged;
    for (auto slot : slots) {
      if (slot >= ctx.GetInputCount()) throw std::runtime_error("Missing resident input");
      auto input = ctx.GetInput(slot);
      cl_mem buffer =
          static_cast<cl_mem>(const_cast<void*>(input.GetTensorRawData()));
      if (!is_resident_buffer(device, buffer)) {
        const auto info = input.GetTensorTypeAndShapeInfo();
        const size_t bytes =
            info.GetElementCount() * tensor_element_size(info.GetElementType());
        std::unique_ptr<_cl_mem, decltype(&release_resident_buffer)> stage(
            allocate_resident_buffer(device, bytes ? bytes : 1),
            release_resident_buffer);
        if (bytes)
          write_resident_buffer(device, stage.get(), input.GetTensorRawData(),
                                bytes);
        buffer = stage.get();
        staged.push_back(std::move(stage));
      }
      args.push_back(buffer);
    }
    std::unique_ptr<_cl_mem, decltype(&release_resident_buffer)> workspace(nullptr,release_resident_buffer);
    if (!prepare.empty()) {
      const size_t vectors = workspace_vectors ? workspace_vectors : 2048*(26+64);
      workspace.reset(allocate_resident_buffer(device,vectors*sizeof(cl_float4)));
      dispatch_resident(device,prepare,{args[0],args[1],args[2],workspace.get()},vectors,0);
      args.push_back(workspace.get());
    }
    auto output = ctx.GetOutput(0, shape);
    args.push_back(static_cast<cl_mem>(output.GetTensorMutableRawData()));
    dispatch_resident(device, source, args, global, local);
  }
};

template<class T>
T attribute(const Ort::ConstNode& n, const char* name, T fallback) {
  for (auto& a : n.GetAttributes())
    if (a.GetName() == name) Ort::ThrowOnError(a.GetValue(fallback));
  return fallback;
}

// GridSample kernel shared by the static path and the runtime JIT. The data
// tensor is [n,1,32,100] and the grid [n,32,100,2], both flattened, so one
// work-item per data element works for any batch size.
inline ResidentOp make_gridsample_op(std::size_t n) {
  ResidentOp plan;
  if (n == 0 || n > static_cast<std::size_t>(INT32_MAX) / 3200) return plan;
  plan.shape = {static_cast<int64_t>(n), 1, 32, 100};
  plan.global = n * 3200;
  plan.slots = {0, 1};
  plan.source = R"(__kernel void apply(__global const float* x,__global const float* g,__global float* y){uint i=get_global_id(0),n=i/3200;
      float u=clamp((g[2*i]+1.f)*49.5f,0.f,99.f),v=clamp((g[2*i+1]+1.f)*15.5f,0.f,31.f);
      int a=(int)u,b=(int)v,c=min(99,a+1),d=min(31,b+1);
      y[i]=mix(mix(x[n*3200+b*100+a],x[n*3200+b*100+c],u-a),mix(x[n*3200+d*100+a],x[n*3200+d*100+c],u-a),v-b);})";
  return plan;
}

// Gemm/MatMul kernel shared by the static capability path and the
// runtime JIT used for dynamic shapes. Slots are [x, w, (b)].
inline ResidentOp make_gemm_op(bool trans, std::size_t N, std::size_t K,
                               bool bias) {
  ResidentOp plan;
  if (N == 0 || K == 0 || K > static_cast<std::size_t>(INT32_MAX) / N)
    return plan;
  plan.slots = {0, 1};
  std::string args = "__global const float* x,__global const float* w,";
  if (bias) {
    args += "__global const float* b,";
    plan.slots.push_back(2);
  }
  std::ostringstream body;
  body << "uint N=" << N << ",K=" << K << ",r=i/N,c=i%N;float s=0;";
  if (bias) body << "s=b[c];";
  const char* vector_setting = std::getenv("OPENCL_EP_GEMM_VEC");
  const bool vector_loads =
      trans && K % 4 == 0 &&
      (!vector_setting || std::string(vector_setting) != "0");
  if (vector_loads) {
    // Same FMA order as the scalar loop, with float4 loads.
    body << "for(uint k=0;k<K;k+=256){float part=0.f;uint e=min(K,k+256u);"
            "for(uint j=k;j<e;j+=4){float4 a4=vload4(0,x+r*K+j),w4=vload4(0,w+c*K+j);"
            "part=fma(a4.s0,w4.s0,part);part=fma(a4.s1,w4.s1,part);"
            "part=fma(a4.s2,w4.s2,part);part=fma(a4.s3,w4.s3,part);}s+=part;}y[i]=s;";
  } else {
    body << "for(uint k=0;k<K;k+=256){float part=0.f;"
            "for(uint j=k;j<min(K,k+256u);++j)part=fma(x[r*K+j],w["
         << (trans ? "c*K+j" : "j*N+c") << "],part);s+=part;}y[i]=s;";
  }
  plan.source = "__kernel void apply(" + args + "__global float* y){" +
                "uint i=get_global_id(0);" + body.str() + "}";
  return plan;
}

// LSTM kernel (26 steps, hidden 256, bidirectional IOFC) for any batch.
// `source` holds the main body and `prepare` projects inputs and packs the
// recurrent weights; slots are assigned by the caller.
inline ResidentOp make_lstm_op(std::size_t batch, std::size_t input_size) {
  ResidentOp plan;
  if (batch == 0 || (input_size != 512 && input_size != 256) ||
      batch > static_cast<std::size_t>(INT32_MAX) / 2048)
    return plan;
  const std::string n = std::to_string(batch);
  const std::string n26 = std::to_string(batch * 26);
  plan.shape = {26, 2, static_cast<int64_t>(batch), 256};
  plan.global = batch * 512;
  plan.local = 256;
  plan.workspace_vectors = (batch * 26 + 64) * 2048;
  plan.prepare = R"(
      __kernel void apply(__global const float* x,__global const float* w,
                          __global const float* r,__global float4* packed){
        uint i=get_global_id(0),q=i%2048,t=i/2048;
        if(t>=)" + n26 + R"(){packed[i]=vload4(t-)" + n26 + R"(,r+q*256);return;}
        uint nb=t/26,step=t%26;
        const uint K=)" + std::to_string(input_size) + R"(;
        float4 a=0.f;
        for(uint k=0;k<K;k+=4)a=fma(vload4(0,x+(step*)" + n + R"(+nb)*K+k),vload4(0,w+q*K+k),a);
        packed[i]=a;
      })";
  plan.source = "__kernel void apply(__global const float* x,__global const float* w,"
      "__global const float* r,__global const float* b,__global const float* h0,"
      "__global const float* c0,__global const float4* packed,__global float* y){"
      "uint i=get_global_id(0);" + std::string(R"(
      uint j=i%256,nb=i/512,d=(i/256)%2;
      __local float h[256];
      float cell=c0[(d*)" + n + R"(+nb)*256+j];
      h[j]=h0[(d*)" + n + R"(+nb)*256+j];
      for(uint step=0;step<26;++step){
        barrier(CLK_LOCAL_MEM_FENCE);
        uint t=d?25-step:step;
        float gate[4];
        for(uint g=0;g<4;++g){
          uint q=d*1024+g*256+j;
          float4 a=packed[(nb*26+t)*2048+q],z=0.f;
          for(uint k=0;k<64;++k)z=fma(vload4(k,h),packed[()" + n26 + R"(+k)*2048+q],z);
          float v=dot(a+z,(float4)(1.f))+b[d*1024+q]+b[d*1024+q+1024];
          gate[g]=g==3?tanh(v):1.f/(1.f+exp(-v));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        cell=cell*gate[2]+gate[0]*gate[3];
        h[j]=gate[1]*tanh(cell);y[((t*2+d)*)" + n + R"(+nb)*256+j]=h[j];
      })") + "}";
  return plan;
}

inline ResidentOp make_resident_op(const Ort::ConstNode& n, bool requantize=false) {
  using Shape = std::vector<int64_t>;
  const auto op = n.GetOperatorType();
  // Schema revisions resolved by ONNX for the tested opsets 17 and 18.
  static const std::unordered_map<std::string, int> supported{
      {"Relu",14},{"Tanh",13},{"GlobalAveragePool",1},{"Squeeze",13},
      {"Gemm",13},{"MatMul",13},{"GridSample",16},{"LSTM",14},{"ArgMax",13},
      {"OneHot",11},{"Cast",13},{"QuantizeLinear",13},{"DequantizeLinear",13}};
  const auto schema = supported.find(op);
  if (schema == supported.end() || n.GetSinceVersion()!=schema->second ||
      (!n.GetDomain().empty() && n.GetDomain() != "ai.onnx")) return {};
  const auto in = n.GetInputs(), out = n.GetOutputs();
  if (in.empty() || out.empty() || in[0]==nullptr || out[0]==nullptr) return {};
  const auto shape = [](const Ort::ConstValueInfo& v) {
    return v.TypeInfo().GetTensorTypeAndShapeInfo().GetShape();
  };
  const auto type = [](const Ort::ConstValueInfo& v) {
    return v.TypeInfo().GetTensorTypeAndShapeInfo().GetElementType();
  };
  constexpr auto fp = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  constexpr auto i64 = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
  ResidentOp plan;
  plan.shape = shape(out[0]);
  plan.global = 1;
  for (auto d : plan.shape) {
    if (d <= 0 || plan.global > size_t(INT32_MAX / d)) return {};
    plan.global *= d;
  }
  const auto x = shape(in[0]);
  size_t input_count=1;
  for (auto d : x) {
    if (d<=0 || input_count>size_t(INT32_MAX/d)) return {};
    input_count*=d;
  }
  const auto integer = [&](const char* key, int64_t def) { return attribute(n,key,def); };
  const auto text = [&](const char* key) { return attribute(n,key,std::string{}); };
  std::ostringstream body;
  std::string args = "__global const float* x,";
  std::string result = "float";
  plan.slots = {0};
  if (op=="QuantizeLinear" || op=="DequantizeLinear") {
    const bool quant = op=="QuantizeLinear";
    if (in.size()!=3 || in[2]==nullptr || type(in[1])!=fp || shape(in[1])!=shape(in[2]) ||
        (quant ? type(in[0])!=fp || type(out[0])!=type(in[2]) :
                 type(out[0])!=fp || type(in[0])!=type(in[2])) ||
        x!=plan.shape || integer("block_size",0)!=0) return {};
    const auto z = type(in[2]);
    if (z!=ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 && z!=ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 &&
        (quant || z!=ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32)) return {};
    const std::string t = z==ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8?"uchar":
                          z==ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8?"char":"int";
    const auto scale = shape(in[1]);
    if (scale.empty()) body << "uint j=0;";
    else if (scale.size()==1 && integer("axis",1)==0 && !x.empty() && scale[0]==x[0])
      body << "uint j=i/" << plan.global/x[0] << ";";
    else return {};
    plan.slots={0,1,2};
    args="__global const "+(quant?std::string("float"):t)+"* x,__global const float* s,__global const "+t+"* z,";
    if (quant) {
      if (!requantize) result=t;
      body << "float q=quotient(x[i],s[j]);int v=convert_" << t << "_sat_rte(rint(q)+(float)z[j]);"
           << (requantize ? "y[i]=(float)(v-z[j])*s[j];" : "y[i]=v;");
    } else body << "y[i]=(float)((long)x[i]-(long)z[j])*s[j];";
  } else if (op == "OneHot") {
    if (in.size()!=3 || !in[1].IsConstantInitializer() ||
        type(in[0])!=i64 || type(in[1])!=i64 || type(in[2])!=i64 ||
        x!=Shape{1} || shape(in[2])!=Shape{2} || integer("axis",-1)!=-1 ||
        plan.shape.size()!=2 || plan.shape[0]!=1 || type(out[0])!=i64) return {};
    args = "__global const long* x,__global const long* values,";
    plan.slots = {0,2};
    result = "long";
    body << "long j=x[0];if(j<0)j+=" << plan.global << ";y[i]=values[j==i];";
  } else if (op == "Cast") {
    if (type(in[0])!=i64 || type(out[0])!=fp) return {};
    args = "__global const long* x,";
    body << "y[i]=(float)x[i];";
  } else if (op == "ArgMax") {
    if (type(in[0])!=fp || x.size()!=2 || x[1]<=0 || integer("axis",0)!=1 ||
        integer("select_last_index",0)!=0 || plan.global!=size_t(x[0])) return {};
    result = "long";
    body << "uint N=" << x[1] << ",best=0;for(uint j=1;j<N;++j)"
            "if(x[i*N+j]>x[i*N+best])best=j;y[i]=best;";
  } else if (type(in[0])!=fp || type(out[0])!=fp) return {};
  else if (op=="Relu") body << "y[i]=fmax(0.0f,x[i]);";
  else if (op=="Tanh") body << "y[i]=tanh(x[i]);";
  else if (op=="Squeeze") {
    if (input_count!=plan.global || (in.size()>1 && !in[1].IsConstantInitializer())) return {};
    body << "y[i]=x[i];";
  } else if (op=="GlobalAveragePool") {
    if (x.size()!=4 || plan.shape!=Shape{x[0],x[1],1,1}) return {};
    body << "uint N=" << x[2]*x[3] << ";float4 a=0.f;uint j=0;"
            "for(;j+4<=N;j+=4)a+=vload4(0,x+i*N+j);"
            "float s=(a.x+a.z)+(a.y+a.w);for(;j<N;++j)s+=x[i*N+j];y[i]=quotient(s,(float)N);";
  } else if (op=="Gemm" || op=="MatMul") {
    const bool bias = op=="Gemm";
    if (in.size()!=(bias?3u:2u) || type(in[1])!=fp || integer("transA",0) ||
        attribute(n,"alpha",1.f)!=1.f || attribute(n,"beta",1.f)!=1.f) return {};
    const auto w = shape(in[1]);
    const auto matrix = [](const Shape& s) { return s.size()==2 || (s.size()==3 && s[0]==1); };
    if (!matrix(x) || !matrix(w) || !matrix(plan.shape) ||
        in[0].GetName()==in[1].GetName()) return {};
    const auto N = plan.shape.back(), K = x.back();
    const bool trans = integer("transB",0)!=0;
    if (w.back()!=(trans?K:N) || w[w.size()-2]!=(trans?N:K) ||
        K>INT32_MAX/N || plan.shape[plan.shape.size()-2]!=x[x.size()-2]) return {};
    if (bias && (in[2]==nullptr || shape(in[2])!=Shape{N} || type(in[2])!=fp)) return {};
    auto gemm_plan = make_gemm_op(trans, static_cast<std::size_t>(N),
                                  static_cast<std::size_t>(K), bias);
    if (gemm_plan.source.empty()) return {};
    plan.source = std::move(gemm_plan.source);
    plan.slots = std::move(gemm_plan.slots);
  } else if (op=="GridSample") {
    if (x!=Shape{1,1,32,100} || in.size()!=2 || type(in[1])!=fp || shape(in[1])!=Shape{1,32,100,2} ||
        text("padding_mode")!="border" || text("mode")!="bilinear" || integer("align_corners",0)!=1) return {};
    auto gridsample = make_gridsample_op(1);
    plan.source = std::move(gridsample.source);
    plan.slots = std::move(gridsample.slots);
  } else if (op=="LSTM") {
    // ONNX IOFC order, one synchronized workgroup per direction.
    if (x.size()!=3 || x[0]!=26 || x[1]!=1 || (x[2]!=512 && x[2]!=256) ||
        text("direction")!="bidirectional" || integer("hidden_size",0)!=256 ||
        integer("layout",0) || integer("input_forget",0) || in.size()<6 || in.size()>7 ||
        in[3]==nullptr || shape(in[1])!=Shape{2,1024,x[2]} || shape(in[2])!=Shape{2,1024,256} ||
        shape(in[3])!=Shape{2,2048} || plan.shape!=Shape{26,2,1,256}) return {};
    for (auto& a : n.GetAttributes())
      if (a.GetName()=="clip" || a.GetName()=="activations") return {};
    for (size_t j=1;j<out.size();++j)
      if (out[j]!=nullptr && !out[j].GetConsumers().empty()) return {};
    size_t h=in.size()-2;
    if (h==5 && in[4]!=nullptr && !in[4].GetName().empty()) return {};
    if (in[h]==nullptr || in[h+1]==nullptr || shape(in[h])!=Shape{2,1,256} ||
        shape(in[h+1])!=Shape{2,1,256}) return {};
    auto lstm = make_lstm_op(1, static_cast<std::size_t>(x[2]));
    if (lstm.source.empty()) return {};
    plan.source = std::move(lstm.source);
    plan.prepare = std::move(lstm.prepare);
    plan.workspace_vectors = lstm.workspace_vectors;
    plan.global = lstm.global;
    plan.local = lstm.local;
    plan.slots={0,1,2,3,4,in[h].GetName()==in[h+1].GetName()?4u:5u};
  } else return {};
  if (plan.source.empty())
    plan.source="#pragma OPENCL FP_CONTRACT OFF\n__kernel void apply("+args+"__global "+result+
        "* y){uint i=get_global_id(0);"+body.str()+"}";
  if (op=="QuantizeLinear" || op=="GlobalAveragePool") {
    // Correct reciprocal rounding on devices without correctly-rounded divide.
    plan.source=R"(
      inline float quotient(float x,float d){
        float inv=1.f/d,q=x*inv;
        if(!isfinite(q))return x/d;
        q=fma(fma(-q,d,x),inv,q);
        return fma(fma(-q,d,x),inv,q);
      }
    )"+plan.source;
  }
  return plan;
}

// Consecutive single-consumer elementwise nodes compile to one kernel.
inline bool chainable_op(const std::string& op) {
  static const std::unordered_set<std::string> ops{
      "Add","Sub","Mul","Div","Tanh","Sigmoid","Relu","Sqrt"};
  return ops.count(op) != 0;
}

inline std::string chain_expression(const std::string& op,
                                    const std::vector<std::string>& in) {
  if (op=="Add") return "("+in[0]+"+"+in[1]+")";
  if (op=="Sub") return "("+in[0]+"-"+in[1]+")";
  if (op=="Mul") return "("+in[0]+"*"+in[1]+")";
  if (op=="Div") return "("+in[0]+"/"+in[1]+")";
  if (op=="Tanh") return "tanh("+in[0]+")";
  if (op=="Sigmoid") return "(1.f/(1.f+exp(-"+in[0]+")))";
  if (op=="Relu") return "fmax("+in[0]+",0.f)";
  if (op=="Sqrt") return "sqrt("+in[0]+")";
  return {};
}

// `slots` maps each partition input name to its kernel argument index.
inline ResidentOp make_chain_op(
    const std::vector<Ort::ConstNode>& nodes,
    const std::unordered_map<std::string, std::size_t>& slots) {
  ResidentOp plan;
  if (nodes.size() < 2 || nodes.size() > 4) return {};
  const auto shape = [](const Ort::ConstValueInfo& v) {
    return v.TypeInfo().GetTensorTypeAndShapeInfo().GetShape();
  };
  const auto type = [](const Ort::ConstValueInfo& v) {
    return v.TypeInfo().GetTensorTypeAndShapeInfo().GetElementType();
  };
  constexpr auto fp = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  plan.shape = shape(nodes[0].GetOutputs()[0]);
  plan.global = 1;
  for (auto d : plan.shape) {
    if (d <= 0 || plan.global > size_t(INT32_MAX / d)) return {};
    plan.global *= static_cast<size_t>(d);
  }
  std::unordered_map<std::string, std::string> values;
  std::ostringstream body;
  std::vector<const Ort::ConstNode*> pending;
  for (const auto& node : nodes) pending.push_back(&node);
  std::string last_output;
  while (!pending.empty()) {
    bool progress = false;
    for (size_t index = 0; index < pending.size() && !progress; ++index) {
      const auto& node = *pending[index];
      bool ready = true;
      for (const auto& input : node.GetInputs()) {
        if (!input) { ready = false; break; }
        if (values.count(input.GetName())) continue;
        const auto found = slots.find(input.GetName());
        if (found == slots.end() || shape(input) != plan.shape ||
            type(input) != fp) {
          ready = false;
          break;
        }
        values[input.GetName()] = "i" + std::to_string(found->second);
      }
      if (!ready) continue;
      std::vector<std::string> in;
      for (const auto& input : node.GetInputs())
        in.push_back(values[input.GetName()]);
      const auto outputs = node.GetOutputs();
      if (outputs.empty() || !outputs[0] ||
          shape(outputs[0]) != plan.shape)
        return {};
      const std::string expression =
          chain_expression(node.GetOperatorType(), in);
      if (expression.empty()) return {};
      const std::string name = "n" + std::to_string(values.size());
      body << "float " << name << "=" << expression << ";";
      last_output = outputs[0].GetName();
      values[last_output] = name;
      pending.erase(pending.begin() + index);
      progress = true;
    }
    if (!progress) return {};
  }
  std::string args;
  for (std::size_t slot = 0; slot < slots.size(); ++slot)
    args += "__global const float* i" + std::to_string(slot) + ",";
  plan.source = "__kernel void apply(" + args + "__global float* y){" +
                "uint i=get_global_id(0);" + body.str() + "y[i]=" +
                values[last_output] + ";}";
  plan.slots.resize(slots.size());
  for (std::size_t slot = 0; slot < slots.size(); ++slot)
    plan.slots[slot] = slot;
  return plan;
}
} // namespace opencl_ep
