// Immutable per-candidate HIP/HSACO loader for GLM-XT MORI kernels.
// Exactly one candidate per handle. Python retains all published handles until process exit.
#include "glmxt_mono_abi_v1.h"
#include <hip/hip_runtime.h>
#include <new>
#include <cstring>

namespace mori { namespace shmem { int ShmemModuleInit(void*); } }

namespace {
const char* names[] = {"glmxt_mono_draft", "glmxt_mono_verify", "glmxt_mono_extend",
                       "glmxt_mono_verify_lo", "glmxt_mono_verify_hi", "glmxt_mono_decode"};
struct Candidate {
    PlanV1 plan;
    int dev;
    hipModule_t mod{};
    hipFunction_t f[6]{};
};
}
extern "C" int glmxt_candidate_v1(const PlanV1* p, int dev, const void* image,
                                  void** result, int* blocks) {
    if (!result || !p || !image || !blocks) return -1;
    *result=nullptr;
    if (p->header.abi!=1 || p->header.bytes!=sizeof(PlanV1) ||
        p->header.layout_hash!=GLMXT_LAYOUT_HASH || !p->context || !p->io ||
        !p->workspace || p->slots<2 || p->rank>=16 || p->world!=16 ||
        p->dp!=1 || p->attn_tp!=16 || p->ep!=16 || p->width!=6 ||
        p->launches!=3 || p->transport!=1) return -2;
    for (int i=0;i<5;++i) if (p->buckets[i]!=(1u<<i)) return -3;
    int current=-1;
    hipDeviceProp_t prop{};
    if (hipGetDevice(&current)!=hipSuccess || current!=dev ||
        hipGetDeviceProperties(&prop,dev)!=hipSuccess || prop.multiProcessorCount!=64 ||
        prop.warpSize!=64 || std::strncmp(prop.gcnArchName,"gfx938",6)!=0) return -4;
    if (hipDeviceSynchronize()!=hipSuccess) return -5;
    Candidate* h=new(std::nothrow) Candidate{};
    if (!h) return -6;
    h->plan=*p; h->dev=dev;
    // Cleanup only unexposed handles. No live/retired module is unloaded here.
    auto fail=[&](int rc) {
        if (h->mod) (void)hipModuleUnload(h->mod);
        delete h; return rc;
    };
    if (hipModuleLoadData(&h->mod,image)!=hipSuccess || !h->mod) return fail(-10);
    hipDeviceptr_t state=0;
    size_t bytes=0;
    if (hipModuleGetGlobal(&state,&bytes,h->mod,"_ZN4mori5shmem15globalGpuStatesE")!=hipSuccess
        || !state || bytes!=200) return fail(-11);
    for (int i=0;i<6;++i) {
        if (hipModuleGetFunction(&h->f[i],h->mod,names[i])!=hipSuccess || !h->f[i])
            return fail(-20-i);
        blocks[i]=0;
        if (hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(&blocks[i],h->f[i],256,0)!=hipSuccess
            || blocks[i]<1) return fail(-30-i);
    }
    // Called once after resident MORI startup, never ShmemInitAttr or ShmemMalloc.
    if (mori::shmem::ShmemModuleInit(reinterpret_cast<void*>(h->mod))!=0) return fail(-40);
    if (hipDeviceSynchronize()!=hipSuccess) return fail(-41);
    *result=h;
    return 0;
}

extern "C" int glmxt_candidate_run_v1(void* ptr, uint32_t bucket,uint32_t slot, hipStream_t stream) {
    auto* h=static_cast<const Candidate*>(ptr);
    if (!h || slot>=h->plan.slots) return -1;
    int i=0;
    for (;i<5 && h->plan.buckets[i]!=bucket;++i) {}
    if (i==5) return -2;
    int dev=-1;
    if (hipGetDevice(&dev)!=hipSuccess || dev!=h->dev) return -3;
    auto* ctx=reinterpret_cast<const ContextV1*>(h->plan.context);
    auto* io=reinterpret_cast<RoundIOV1*>(h->plan.io)+size_t(i)*h->plan.slots+slot;
    auto* ws=reinterpret_cast<WorkspaceV1*>(h->plan.workspace);
    void* args[]={&ctx,&io,&ws};
    for (int k=0;k<3;++k) {
        if (hipModuleLaunchKernel(h->f[k],64,1,1,256,1,1,0,stream,args,nullptr)!=hipSuccess)
            return -10-k;
    }
    return hipGetLastError()==hipSuccess ? 0 : -20;
}
