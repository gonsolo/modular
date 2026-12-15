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

from std.sys.info import stdlib_plugin
from std.testing import TestSuite, assert_equal

from max._plugin.intel import (
    IntelStdPlugin,
    IntelStdPluginHooks,
)
from max._plugin.intel.targets import _xe2_target


def test_xe2_names_intel_std_plugin() raises:
    assert_equal(
        stdlib_plugin[_xe2_target._mlir_value](),
        StringLiteral[IntelStdPlugin.name]().as_string_slice(),
    )


def test_xe2_selects_intel_std_plugin_hooks() raises:
    comptime target = _xe2_target
    comptime assert target.stdlib_plugin == IntelStdPluginHooks[target]


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
