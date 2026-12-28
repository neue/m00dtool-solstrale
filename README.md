# m00dtool-solstrale

An example implementation of an external rendering engine node.

A renderer of 3D scenes for [m00d](https://github.com/neue/m00d-tool) as a node pack (API 1):
[Solstrale](https://github.com/DanielPettersson/solstrale-rust), Daniel Pettersson's path
tracer, on the GPU, in a native Rust worker.

m00d has the same renderer built in, as **Render Solstrale**. This one draws the same scene from
the same triangles with the same version of Solstrale, in a process of its own, so that the two
can be held against each other. It is also the example of a renderer in a node pack: m00d's
`docs/spec/external-renderers.md` has the rules it goes by.

## The node

**Render Solstrale (External)** is under **generators**. Give it the `scene` of an SDF Modeller,
or link its `engine` to a modeller, which then draws its own picture with it.

| Param | |
|---|---|
| **Width**, **Height** | The picture's size. 0 is the scene's own, and with one of the two given the other keeps the scene's shape |
| **Camera** | What the picture is seen through: `Editor`, the modeller's view, or a camera of the scene, with its depth of field where that is on |
| **Samples** | How often each pixel is traced. More is less grain |
| **Bounces** | How far light is followed from surface to surface |
| **Mesh** | How finely m00d turns the scene into triangles |
| **Denoise** | Smooths what grain is left, at the last sample |
| **Sky Color** | What lights the scene from all round. With an image on the modeller's `hdri`, the image's mean colour takes its place |
| **Tone Map**, **Exposure** | How the light is brought into what a screen shows. Neither traces anything again |

**Progress** says how far it is. The picture is there from the first sample and gets better.

## Install

Needs Rust 1.98 or later from https://rustup.rs, and a GPU with Metal, Vulkan or DirectX 12 that
offers arrays of textures.

1. Put the pack where m00d looks. Either point m00d at the folder that **contains** it:

   ```sh
   m00d --packs-dir /path/to/tool-external-nodes
   ```

   or link it into the settings folder:

   ```sh
   ln -s /path/to/tool-external-nodes/m00dtool-solstrale "$HOME/Library/Application Support/m00d/nodes/"
   ```

2. Build it: `packs build m00dtool-solstrale` in the console (backtick), or
   `m00d packs build m00dtool-solstrale` in a terminal (add `--packs-dir ...` if you use that).
   It takes a minute or two.

If you started m00d itself with `cargo run`, build from a terminal instead. The build would
otherwise use the Rust version of m00d's own folder.

## How it differs from the built-in

The picture is the same, down to the grain, but for a stray pixel here and there. Two scenes differ
by more: an image about the scene can give a sky a little off the built-in's (0.3% in the one
tried), and a parallel camera has dark specks in both renderers, though not the same ones. It takes
as long, to within a tenth of a second. The numbers are in m00d's
`docs/spec/external-renderers.md`. What is not the same is how it gets there:

- **It has a GPU device of its own.** Solstrale's batches and m00d's own drawing share the GPU,
  but no queue, and a fault of the one does not take the other down.
- **Pictures come over shared memory**, the first at once and then at most ten a second. The
  built-in shows every batch without copying it anywhere.
- **The look is done on the CPU**, as the picture is written out, with the curves of m00d's shader.
- **Several nodes work at once**, up to four requests.
- **While a shape is being dragged** the last picture stays up until the changed scene has one. The
  built-in turns that last picture with the camera meanwhile.
- **An image about the scene** arrives 64 pixels wide, as only its mean is used.
- **In a drag** the pictures are as recent as the built-in's, and from a quarter to a half as many.

What both have in common, as it is Solstrale's way: the sky is one colour, light under a surface is
not followed, and lights are shapes that the camera sees. Point and area lights beside a sun come
out dim and grainy, and both warn of it: `m00d render` then writes no file without
`--allow-warnings`.

## How it works

m00d meshes the scene and sends the triangles, their materials, the lights and the camera. The
worker hands them to Solstrale at a size its sums are good at, and keeps what it built: a new
camera on the same scene goes to the renderer already at work, and a new size or count of samples
is another renderer on the same tree. In a modeller, where one sample of the whole picture takes
longer than 6 ms, a smaller picture follows the camera, and the whole one begins when it is let be.

A third of a second after nobody asks for a picture any more, the worker stops tracing. It keeps
the last two scenes, for when someone does.

```
m00d-pack.toml             the manifest
worker/src/main.rs         the node: a request's picture, as it gets on
worker/src/studio.rs       what is kept from request to request
worker/src/job.rs          Solstrale at work on a scene, on threads of its own
worker/src/world.rs        the scene as Solstrale has it: size, lights, floor, sky, camera
worker/src/surface.rs      its materials
worker/src/picture.rs      the picture as m00d has it
worker/src/look.rs         exposure and tone curves
worker/src/gpu.rs          opens the GPU
worker/src/m00d_worker.rs  m00d's worker SDK, copied from its example pack
worker/tests/              the worker driven as m00d drives it
tests/                     a graph for `m00d render`
```

## Developing

```sh
cargo test --release --manifest-path worker/Cargo.toml
```

The tests draw with the GPU, and need no m00d. They run on macOS and Linux.

The graph in `tests/` draws one scene with this node and with the built-in one:

```sh
m00d render tests/render-solstrale.json --packs-dir .. -n External -o external.png
m00d render tests/render-solstrale.json --packs-dir .. -n Built-in -o built-in.png
```

`--trust-packs` draws with a worker that `packs build` has not seen. A changed worker needs
building again.

m00d measures the two against each other, and checks that the picture gets better as it is looked
at, with a test in its own repository:

```sh
M00D_SOLSTRALE=/path/to/tool-external-nodes \
  cargo test -p m00d-app --test external_renderer -- --ignored --nocapture --test-threads=1
```

## Credits

Solstrale is by [Daniel Pettersson](https://github.com/DanielPettersson/solstrale-rust), under the
Apache License 2.0. The worker is a port of m00d's own Render Solstrale. The tone curves are
Khronos PBR Neutral, AgX by Troy Sobotka in Benjamin Wrensch's fit, and ACES in Stephen Hill's.
