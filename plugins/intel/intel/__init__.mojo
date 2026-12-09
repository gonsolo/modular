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
"""Intel GPU support for Mojo as a vendor plugin: the stdlib and MAX hooks and
the targets that carry them."""

from .std_plugin import LevelZeroPlugin, LevelZeroPluginHooks
from .hal_extensions import LevelZeroHALExtensions
from .max_plugin import LevelZeroMaxPlugin, LevelZeroMaxPluginHooks
from .targets import IntelXe2, LevelZeroTargets, default_target, intel_xe2
