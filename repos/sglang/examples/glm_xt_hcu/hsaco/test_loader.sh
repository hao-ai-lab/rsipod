#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/hip"

extra_inc=()
if [[ -n "${GLMXT_CSRC_DIR:-}" && -d "${GLMXT_CSRC_DIR}" ]]; then
  extra_inc=(-I"${GLMXT_CSRC_DIR}")
else
  cat > "$tmp/glmxt_mono_abi_v1.h" <<'CPP'
#pragma once
#include <cstdint>
constexpr uint64_t GLMXT_LAYOUT_HASH = 0x1eb1967fefda2700ULL;
struct HeaderV1 { uint32_t abi; uint32_t bytes; uint64_t layout_hash; };
struct PlanV1 {
  HeaderV1 header;
  uint64_t context;
  uint64_t io;
  uint64_t workspace;
  uint32_t slots;
  uint32_t rank;
  uint32_t world;
  uint32_t dp;
  uint32_t attn_tp;
  uint32_t ep;
  uint32_t width;
  uint32_t launches;
  uint32_t transport;
  uint32_t buckets[5];
};
struct ContextV1 { uint64_t reserved; };
struct RoundIOV1 { uint64_t reserved; };
struct WorkspaceV1 { uint64_t reserved; };
CPP
fi

cat > "$tmp/hip/hip_runtime.h" <<'CPP'
#include <cassert>
#include <cstdint>
#include <vector>
using hipModule_t=void*;
using hipFunction_t=void*;
using hipStream_t=void*;
using hipDeviceptr_t=uint64_t;
constexpr int hipSuccess=0;
struct hipDeviceProp_t { int multiProcessorCount=64;int warpSize=64;char gcnArchName[7]="gfx938";};
int which=0,init=0,unloads=0,fn=0,seen=0;
std::vector<int> order;
int hipGetDevice(int* dev){*dev=2;return 0;}
int hipGetDeviceProperties(hipDeviceProp_t*,int){return 0;}
int hipDeviceSynchronize(){return 0;}
int hipModuleLoadData(void** out,const void* p){*out=(void*)p;fn=0;seen=0;return 0;}
int hipModuleUnload(void*){++unloads;return 0;}
int hipModuleGetGlobal(uint64_t* state,size_t* n,void*,const char*){*state=1;*n=which==1?199:200;return 0;}
int hipModuleGetFunction(void** p,void*,const char*){*p=(void*)(uintptr_t)(++fn);return which==2 && fn==6?-1:0;}
int hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(int* blocks,void*,int n,int dyn){
 assert(n==256 && !dyn); *blocks=(which==3 && ++seen==6)?0:1;return 0;}
namespace mori::shmem {int ShmemModuleInit(void*){assert(fn==6);++init;return which==4?-1:0;}}
int hipGetLastError(){return 0;}
RoundIOV1 ios[10];
int hipModuleLaunchKernel(void* f,int grid,int,int,int block,int,int,int dyn,hipStream_t,void** args,void*){
 assert(grid==64 && block==256 && !dyn);
 assert(*(RoundIOV1**)args[1]==ios+7);
 assert((uintptr_t)*(const ContextV1**)args[0]==11 && (uintptr_t)*(WorkspaceV1**)args[2]==33);
 order.push_back((int)(uintptr_t)f);return 0;}
CPP
cat > "$tmp/test.cc" <<'CPP'
#include "loader.hip"
int main(){
 PlanV1 p{};p.header={1,sizeof(p),GLMXT_LAYOUT_HASH};p.context=11;p.workspace=33;p.io=(uintptr_t)ios;
 p.dp=1;p.attn_tp=p.ep=p.world=16;p.launches=3;p.width=6;p.transport=1;p.slots=2;
 for(int i=0;i<5;i++)p.buckets[i]=1<<i;
 int blocks[6];void *base=nullptr,*candidate=nullptr; char data[16]={};
 assert(!glmxt_candidate_v1(&p,2,data,&base,blocks));
 assert(base && init==1 && unloads==0);
 for(which=1;which<=4;++which){
   assert(glmxt_candidate_v1(&p,2,data,&candidate,blocks)<0);
   assert(!candidate && unloads==which && init==(which==4?2:1));
 }
 assert(!glmxt_candidate_run_v1(base,8,1,nullptr));
 assert((order==std::vector<int>{1,2,3}));
 assert(glmxt_candidate_run_v1(base,8,2,nullptr)<0);
 assert(glmxt_candidate_run_v1(base,3,1,nullptr)<0);
}
CPP
${CXX:-g++} -std=c++17 -I. -I"$tmp" ${extra_inc[@]+"${extra_inc[@]}"} "$tmp/test.cc" -o "$tmp/check"
"$tmp/check"
echo 'PASS fake HIP 200B global, missing sixth symbol, occupancy, MORI failure, slot offset, launch order and retained prior handle'
