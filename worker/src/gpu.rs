//! The GPU, which this worker opens for itself: m00d draws on a device of its own.

use std::sync::OnceLock;

/// What Solstrale binds its textures with, which not every GPU offers.
const BINDING_ARRAY_FEATURES: wgpu::Features = wgpu::Features::TEXTURE_BINDING_ARRAY
    .union(wgpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING);

fn adapter() -> Result<&'static wgpu::Adapter, String> {
    static ADAPTER: OnceLock<Result<wgpu::Adapter, String>> = OnceLock::new();
    let found = ADAPTER.get_or_init(|| {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let options = wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        };
        let adapter = pollster::block_on(instance.request_adapter(&options))
            .map_err(|error| format!("no GPU to trace on: {error}"))?;
        let info = adapter.get_info();
        eprintln!("GPU: {} ({:?})", info.name, info.backend);
        if !adapter.features().contains(BINDING_ARRAY_FEATURES) {
            return Err(format!(
                "Solstrale needs arrays of textures in a shader, which {} does not offer",
                info.name
            ));
        }
        Ok(adapter)
    });
    found.as_ref().map_err(String::clone)
}

/// A device and its queue, for one renderer.
///
/// Solstrale waits for its batches by asking the device, and wgpu does not take well to
/// another thread asking the same one: once in a long while the wait trips over an assertion.
/// So no two renderers share a device. It is a matter of milliseconds to open one, and they
/// are all of one GPU.
pub fn open() -> Result<(wgpu::Device, wgpu::Queue), String> {
    let adapter = adapter()?;
    let descriptor = wgpu::DeviceDescriptor {
        label: Some("m00dtool-solstrale"),
        required_features: BINDING_ARRAY_FEATURES,
        required_limits: adapter.limits(),
        ..Default::default()
    };
    pollster::block_on(adapter.request_device(&descriptor))
        .map_err(|error| format!("the GPU could not be opened: {error}"))
}

/// Whether a picture of this size is one the GPU can hold.
pub fn holds(device: &wgpu::Device, (width, height): (u32, u32)) -> Result<(), String> {
    let limits = device.limits();
    let most = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
    if u64::from(width) * u64::from(height) * 16 > most {
        return Err(format!("{width}x{height} is more than this GPU can hold in one buffer"));
    }
    Ok(())
}
