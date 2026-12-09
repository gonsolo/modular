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

"""Intel GPU targets, each carrying the SPIR-V stdlib and MAX plugins."""

from std.sys import CompilationTarget
from std._gpu.host.info import (
    AcceleratorArchitectureFamily,
    GPUInfo,
    TargetAccelerator,
    TargetAcceleratorCollection,
    TargetAcceleratorType,
    _k,
    _kb,
    _supported_archs_line,
)
from .max_plugin import LevelZeroMaxPlugin
from .std_plugin import LevelZeroPlugin

comptime LEVEL_ZERO_PLUGINS = TypeList.Of[LevelZeroPlugin, LevelZeroMaxPlugin]().values
"""The `opaque_plugin` payload of every Intel target."""


struct LevelZeroTargets(TargetAcceleratorCollection):
    """Intel GPU targets that the Level Zero plugins contribute."""

    comptime vendor_name: String = "Intel"

    comptime RAW_TARGETS = TypeList.Of[
        Trait=TargetAcceleratorType,
        IntelXe2._with_cli_values[["xe2"]],
    ]().values

    @staticmethod
    def normalize_target_arch(target_arch0: StaticString) -> String:
        # "intel:xe2" names the vendor, "level_zero:xe2" the driver API.
        return target_arch0.replace("intel:", "").replace("level_zero:", "")

    @staticmethod
    def supported_archs_message() -> String:
        return String("  ", _supported_archs_line[Self](), "\n\n")


comptime IntelXe2Family = AcceleratorArchitectureFamily(
    warp_size=16,
    threads_per_multiprocessor=8 * 8 * 16,
    shared_memory_per_multiprocessor=128 * _kb,
    max_registers_per_block=64 * _k,
    max_thread_block_size=_k,
)
"""Intel Xe2 GPU architecture family."""

comptime _intel_xe2_target = CompilationTarget[
    _mlir_value=__mlir_attr[
        `#kgen.target<triple = "spirv64-unknown-opencl", `,
        `opaque_plugin = `,
        LEVEL_ZERO_PLUGINS,
        `,`,
        `arch = "xe2", `,
        `features = "", `,
        `data_layout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1", `,
        `simd_bit_width = 128`,
        `> : !kgen.target`,
    ]
]()
"""Target configuration for Intel Xe2 GPUs."""

comptime IntelXe2 = TargetAccelerator[
    GPUInfo.from_family(
        family=IntelXe2Family,
        name="Arc B580",
        api="level_zero",
        arch_name="xe2",
        compute=2.0,  # Xe2
        version="xe2",
        sm_count=20,  # Xe2 cores
    ),
    _intel_xe2_target,
]()
"""Intel Xe2 configuration, sized for the Arc B580 (Xe2-HPG)."""


comptime intel_xe2 = _intel_xe2_target
"""The Xe2 compilation target, for `DeviceContext[intel_xe2]`."""


def default_target() -> type_of(intel_xe2):
    """The target the driver's `mojo_target` property names."""
    return intel_xe2
