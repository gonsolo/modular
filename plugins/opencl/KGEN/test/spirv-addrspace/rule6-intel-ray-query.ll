; ===----------------------------------------------------------------------=== ;
; Copyright (c) 2026, Modular Inc. All rights reserved.
;
; Licensed under the MAX License:
; https://modular.com/legal/max-license
;
; Unless required by applicable law or agreed to in writing, software
; distributed under the License is distributed on an "AS IS" BASIS,
; WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
; See the License for the specific language governing permissions and
; limitations under the License.
; ===----------------------------------------------------------------------=== ;
;
; Intel's ray query builtins are unmangled, so rejection 6 lets them through
; and re-declares them with the mapped pointer types.
;
; ===----------------------------------------------------------------------=== ;

; RUN: kgen-llvm-opt -O0 -S %s -o - | FileCheck %s

target triple = "spirv64-unknown-unknown"

; CHECK-DAG: call spir_func void @intel_ray_query_sync(ptr addrspace(4)
; CHECK-DAG: declare spir_func void @intel_ray_query_sync(ptr addrspace(4))
declare spir_func void @intel_ray_query_sync(ptr)
define spir_kernel void @k(ptr %q) {
  call spir_func void @intel_ray_query_sync(ptr %q)
  ret void
}
