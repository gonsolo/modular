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

"""The optional HAL groups that the Level Zero driver plugin exports."""

from std.collections import OptionalReg
from std.ffi import OwnedDLHandle

from max._driver.max_license.hal.extensions.peer_access import (
    RawPluginPeerAccess,
)
from max._driver.max_license.hal.extensions.traits import (
    HALExtensions,
    SupportsHostPointerV1,
    SupportsPeerAccessV1,
)
from max._driver.max_license.hal.plugins import load_optional
from max._driver.max_license.hal.status import HALError


struct LevelZeroHALExtensions(
    HALExtensions, SupportsHostPointerV1, SupportsPeerAccessV1
):
    """`HALExtensions` implementation for Level Zero devices."""

    comptime PeerGroup = RawPluginPeerAccess

    var _peer: OptionalReg[RawPluginPeerAccess]

    def __init__(
        out self, lib: OwnedDLHandle, so_path: StringSpan
    ) raises HALError:
        self._peer = load_optional[RawPluginPeerAccess](lib, so_path)

    def peer_group(self) -> OptionalReg[Self.PeerGroup]:
        return self._peer
