# Intel GPU plugin

Mojo and MAX on Intel GPUs (Xe2, Arc B580) through the four plugin extension
points of [`max/_plugin`](../../max/mojo/max/_plugin/README.md):

| Directory   | What                                                          |
|-------------|---------------------------------------------------------------|
| `compiler/` | `IntelCompilerPlugin.so`: SPIR-V codegen for `spirv64-unknown-opencl` |
| `driver/`   | `LevelZeroPlugin.so`: the HAL driver plugin on Level Zero      |
| `intel/`    | The `intel` Mojo package: stdlib and MAX hooks, the `xe2` target |
| `overlay/`  | The overlay that registers the target in `max`'s `TARGETS`     |
| `bazel/`    | Opt-in build of IGC and the compute runtime with pending fixes |

Until a target can be registered without an overlay, `:max` builds `max` with
the hooks at `max._plugin.intel`, and `overlay/intel` re-exports them as
`intel`, the package the driver's `mojo_target` property names.

## Build and test

Add `import %workspace%/plugins/intel/intel.bazelrc` to `local.bazelrc`, then:

```sh
bazel build -c opt --config=intel //plugins/intel:all
bazel test -c opt --config=intel //plugins/intel:LevelZeroPluginTest \
    //plugins/intel:test_hal_driver.mojo.test \
    //plugins/intel:test_hal_ops.mojo.test \
    //plugins/intel:test_e2e_driver_ukl.mojo.test \
    //plugins/intel:test_gpt2_kernels_ukl.mojo.test
```

Outside Bazel, set `MODULAR_COMPILER_PLUGINS` to `IntelCompilerPlugin.so` when
compiling and `MODULAR_DRIVER_PLUGINS=level_zero@<path>/LevelZeroPlugin.so`
when running.
