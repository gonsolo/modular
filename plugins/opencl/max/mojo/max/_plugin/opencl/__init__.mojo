# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""MAX plugin hooks for the OpenCL targets.

Besides the two members the trait leaves undefined, only `barrier_fn` is set;
every other hook keeps its `MaxPluginHooks` default.
"""

from std.collections import OptionalReg
from std.ffi import external_call
from std.sys.info import CompilationTarget

from max._driver.max_license.hal.execution_config.gpu_execution_config import (
    GPUExecutionConfiguration,
    _to_gpu_execution_config,
)
from max._driver.max_license.hal.kernel_args import (
    HalKernelArgs,
    UntypedKernelArgsSpan,
)
from max._driver.max_license.hal.plugins import FunctionHandle
from max._driver.max_license.hal.queue import Queue
from max._driver.max_license.hal.status import HALError
from max.gpu.host import (
    ExecutionConfig,
    GridBlockExecutionConfig,
    LaunchAttribute,
)
from max._plugin._shuffle import shuffle_words
from max.gpu.sync.sync import (
    _BarrierPluginHookFnType,
    _SyncwarpPluginHookFnType,
)

from .._trait import DefaultMaxPluginHooks, MaxPlugin, MaxPluginHooks
from .std_plugin import OpenCLPlugin
from .targets import BmgG21Family, IntelCpuFamily, PoclCpuFamily


@inline(.always)
def _barrier():
    # OpenCL C `barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE)`: a
    # work-group barrier that also orders global memory, as `barrier()` does
    # on the other GPUs. The compiler plugin marks the call convergent.
    external_call["_Z7barrierj", NoneType](UInt32(3))


@inline(.always)
def _syncwarp(mask: Int):
    external_call["_Z17sub_group_barrierj", NoneType](UInt32(3))


@inline(.always)
def _shuffle_word(mask: UInt, word: UInt32, offset: UInt32) -> UInt32:
    return external_call["_Z17sub_group_shufflejj", UInt32](word, offset)


struct OpenCLMaxPlugin(MaxPlugin):
    """Provides MAX behavior for the OpenCL targets.

    Each OpenCL target carries this plugin in its `opaque_plugin` payload, so
    MAX selects it from the payload, not by name.
    """

    comptime name: __mlir_type.`!kgen.string` = OpenCLPlugin.name
    comptime HookFor[target: CompilationTarget] = OpenCLMaxPluginHooks[target]


struct OpenCLMaxPluginHooks[hooks_target: CompilationTarget](MaxPluginHooks):
    # Chosen from this target's own arch, not `_accelerator_warp_size()`,
    # which reads whichever device the build targets.
    comptime warp_size = (
        BmgG21Family.warp_size if Self.hooks_target._arch()
        == "bmg-g21" else IntelCpuFamily.warp_size if Self.hooks_target._arch()
        == "intel-cpu" else PoclCpuFamily.warp_size
    )
    comptime barrier_fn: OptionalReg[_BarrierPluginHookFnType] = _barrier
    comptime syncwarp_fn: OptionalReg[_SyncwarpPluginHookFnType] = _syncwarp

    @inline(.always)
    @staticmethod
    def shuffle_idx_fn[
        dtype: DType, simd_width: SIMDLength, //
    ](mask: UInt, val: SIMD[dtype, simd_width], offset: UInt32) -> SIMD[
        dtype, simd_width
    ]:
        return shuffle_words[_shuffle_word](mask, val, offset)

    @inline(.always)
    @staticmethod
    def vote_fn[ret_type: DType](val: Bool) -> Scalar[ret_type]:
        var mask = external_call[
            "_Z16sub_group_balloti", SIMD[DType.uint32, 4]
        ](Int32(Int(val)))
        comptime if ret_type == DType.uint64:
            return (
                mask[0].cast[DType.uint64]()
                | (mask[1].cast[DType.uint64]() << 32)
            ).cast[ret_type]()
        return mask[0].cast[ret_type]()

    comptime ExecutionConfigType = GPUExecutionConfiguration[]
    # A hint only; the SPIR-V lowering drops it.
    comptime max_threads_per_block_metadata: Optional[
        StaticString
    ] = StaticString("kgen.spirv.max_work_group_size")

    @inline(.always)
    @staticmethod
    def _normalize_config[
        ExecutionConfigType: ExecutionConfig,
        o: ImmOrigin,
        //,
    ](
        config: ExecutionConfigType,
        attributes: Span[LaunchAttribute, o],
    ) raises HALError -> Self.ExecutionConfigType:
        comptime assert conforms_to(
            ExecutionConfigType, GridBlockExecutionConfig
        ), "this target only launches grid/block configs"
        return _to_gpu_execution_config(config, attributes=Optional(attributes))

    @staticmethod
    def enqueue[
        target: CompilationTarget,
        Args: HalKernelArgs,
        //,
    ](
        queue: Queue[target],
        func: FunctionHandle,
        args: Args,
        execution_config: Self.ExecutionConfigType,
    ) raises HALError:
        var slots = args.slots()
        queue.execute_grid_block(
            func,
            execution_config,
            args=UntypedKernelArgsSpan(
                slots.addrs.unsafe_ptr(),
                slots.sizes.unsafe_ptr(),
                UInt32(args.num_slots()),
            ),
        )
