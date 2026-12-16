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
"""Tests that template targets select the template stdlib plugin."""

from std.testing import TestSuite

from max._plugin.intel import (
    LevelZeroPluginHooks,
)
from max._plugin.intel.targets import _intel_xe2_target as _xe2_target


def test_xe2_selects_intel_std_plugin_hooks() raises:
    comptime target = _xe2_target
    comptime assert target.stdlib_plugin == LevelZeroPluginHooks[target]


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
