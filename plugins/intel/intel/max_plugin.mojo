# ===----------------------------------------------------------------------=== #
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #

from std.collections import OptionalReg
from std.collections.string.string_span import _get_kgen_string
from std.ffi import external_call
from std.sys.info import CompilationTarget

from max.gpu.sync.sync import (
    _BarrierPluginHookFnType,
    _SyncwarpPluginHookFnType,
)

from std._gpu.host.info import GPUInfo
from max._plugin._shuffle import shuffle_words
from .hal_extensions import LevelZeroHALExtensions
from .targets import IntelXe2
from max._plugin._trait import MaxPlugin, MaxPluginHooks, _check_dims_in_range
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
from max.gpu.host import ExecutionConfig, GridBlockExecutionConfig, LaunchAttribute

# OpenCL CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE.
comptime _LOCAL_AND_GLOBAL_FENCE = UInt32(3)


@inline(.always)
def _barrier():
    external_call["_Z7barrierj", NoneType](_LOCAL_AND_GLOBAL_FENCE)


@inline(.always)
def _syncwarp(mask: Int):
    external_call["_Z17sub_group_barrierj", NoneType](_LOCAL_AND_GLOBAL_FENCE)


@inline(.always)
def _shuffle_word(mask: UInt, word: UInt32, offset: UInt32) -> UInt32:
    # OpenCL sub_group_shuffle(uint, uint): OpGroupNonUniformShuffle; sub-groups have no lane mask.
    return external_call["_Z17sub_group_shufflejj", UInt32](word, offset)


struct LevelZeroMaxPlugin(MaxPlugin):
    """Provides MAX behavior for SPIR-V (Intel GPU) targets."""

    comptime name: __mlir_type.`!kgen.string` = _get_kgen_string["level_zero"]()
    comptime HookFor[target: CompilationTarget] = LevelZeroMaxPluginHooks[target]


struct LevelZeroMaxPluginHooks[hooks_target: CompilationTarget](MaxPluginHooks):
    # The SPIR-V backend requests SIMD16 for every kernel.
    comptime warp_size = 16
    comptime gpu_info: Optional[GPUInfo] = IntelXe2.gpu_info
    comptime ExecutionConfigType = GPUExecutionConfiguration[]
    comptime extensions = LevelZeroHALExtensions
    # A hint only; the SPIR-V lowering drops it.
    comptime max_threads_per_block_metadata: Optional[
        StaticString
    ] = StaticString("kgen.spirv.max_work_group_size")
    comptime barrier_fn: OptionalReg[_BarrierPluginHookFnType] = _barrier
    comptime syncwarp_fn: OptionalReg[_SyncwarpPluginHookFnType] = _syncwarp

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
        _check_dims_in_range(execution_config.get_grid_dim(), "grid_dim")
        _check_dims_in_range(execution_config.get_block_dim(), "block_dim")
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
        var mask = external_call["_Z16sub_group_balloti", SIMD[DType.uint32, 4]](
            Int32(Int(val))
        )
        comptime if ret_type == DType.uint64:
            return (
                mask[0].cast[DType.uint64]() | (mask[1].cast[DType.uint64]() << 32)
            ).cast[ret_type]()
        return mask[0].cast[ret_type]()
