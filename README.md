# NeDO Houdini

<table>
<tr>
<td width="73%">

A set of Houdini vellum-like nodes that simulate cloth, soft bodies and rigid bodies together on your GPU as the timeline plays, with constraints and joints. They run on [NeDO](https://github.com/zhojyu/nedo) (Neural Deformable Optimizer), or on [NeDO in Newton](https://github.com/newton-physics/newton-neural/pull/8) when the scene has rigid bodies.

</td>
<td width="27%"><img src="media/tab_menu.webp" width="100%"></td>
</tr>
</table>

<table>
<tr>
<td width="50%"><video src="https://github.com/user-attachments/assets/e1495f9d-92da-4386-8cbc-7e7057e4a8f2"></video></td>
<td width="50%"><video src="https://github.com/user-attachments/assets/92c08aea-6938-4b34-825f-c186508726b5"></video></td>
</tr>
</table>

<div><video src="https://github.com/user-attachments/assets/411ae0b5-e71c-4a1f-ae8d-070745f95fad"></video></div>

## Examples

The scenes are in `examples/`: `bike.hip`, `clockwork.hip`, `pighead_pump.hip`, `rack_and_toy.hip`:

| | Bodies | Substeps | Iterations | Cook time per frame |
|---|---|---|---|---|
| `bike.hip` | rigid | 5 | 30 | about 200 ms |
| `clockwork.hip` | rigid | 5 | 12 | about 90 ms |
| `pighead_pump.hip` | rigid, cloth (closed) | 5 | 10 | about 70 ms |
| `rack_and_toy.hip` | rigid, cloth, softbody | 5 | 10 | about 100 ms |

Tested on an RTX 3090 Ti with other programs using the GPU.

<img src="media/bike.webp" width="49%"> <img src="media/clockwork.webp" width="49%">

<img src="media/pighead_pump.webp" width="49%"> <img src="media/rack_and_toy.webp" width="49%">

and `examples/demos_old.hip`:  
<img src="media/01_layers_on_sphere.webp" width="24%"> <img src="media/03_drape_pighead.webp" width="24%"> <img src="media/06_resolution_res_5k.webp" width="24%"> <img src="media/07_squishy_pighead.webp" width="24%"> 

<img src="media/04_sewn_layers_electra.webp" width="24%"> <img src="media/09_sewn_characters_capybara.webp" width="24%"> <img src="media/09_sewn_characters_electra.webp" width="24%">

<img src="media/02_twist.webp" width="24%"> <img src="media/08_soft_toys.webp" width="24%">
<img src="media/10_toy_pile.webp" width="24%">

## NeDO vs Vellum

<div><video src="https://github.com/user-attachments/assets/38d266b7-f207-4f94-93dc-4203469785af"></video></div>

Seven cloth strips (10.5k points each) lowered into a glass vase (7,010 points). The physical properties nearly but not fully match on both sides: stretch, bend, friction, thickness, air drag, etc.

## Node Tree

<img src="media/constraints_graph.webp" width="100%">

The nodes are in SOPs, under NeDO in the Tab menu.

The nodes are wired as Vellum's are. NeDO Constraints, NeDO Joint and NeDO Solver have the same three inputs and outputs: Geometry, Constraints and Collider. Chain them by wiring each output into the same input of the next node.

| Node Type | Nodes | |
|---|---|---|
| Bodies (yellow) | NeDO Cloth, NeDO Softbody, NeDO Rigid | set the geometry's type and material: cloth, soft body or rigid body |
| Constraints (cyan) | NeDO Constraints, NeDO Joint | connect points with constraints, rigid pieces with joints |
| Solver (red) | NeDO Solver | solves the scene |

### Inputs and Outputs

The inputs and outputs work like Vellum's: Geometry, Constraints and Collider, in the same order.

- Geometry: cloth, soft bodies and rigid bodies merged, solved together. it starts from its shape at Start Frame, clear of the collider, and keeps its point count
  - `rest` point attribute: the rest shape. without it, the shape at Start Frame
  - `v` point attribute: the start velocity. on a rigid piece `w` is its spin
  - the Bodies nodes' attributes, which can also be painted or set by hand: `cloth_density`, `cloth_stiffness_scale` and `cloth_bend_scale` on points, `young_modulus`, `tet_density` and `tet_stiffness_scale` on primitives
  - out of the Solver: `v`, and `w` on rigid pieces. `N` that came in is made again
- Constraints: the Solver reads primitives by their `type` attribute, so they can be made by hand too: `nedo_pin` (1 point, Soft with a `stiffness`), `nedo_attach` (1 point, `target_path` to a SOP, `target_pts` and `target_weights` of a triangle on it), `nedo_stitch` (a line of 2 or 3 points, `stitch_ratio`), `nedo_distance` (2 points, `restlength`), `nedo_pressure` (`restscale`). the others need a `stiffness` above 0
  - a pin holds its point where the Geometry input has it on each frame: animate the input to move it
  - out of the Solver: the constraints, on the simulated points
- Collider: polygons, closed, keeping its point count. near holes the solver can mistake inside for outside
  - out of the Solver: the collider. with Body Motion on, as the solver moved it

- Joint Points (input, NeDO Joint only): a joint per point. `P` is the anchor, `jointtype` and `piecea` it has to have, a Distance `anchorb` too, other attributes are named as the joint's parameters. Fill from Input turns them into entries of the list

### Parameters

[docs/parameters.md](docs/parameters.md)

### Bodies

<img src="media/nodes_bodies.webp" width="42%">

| Type | Input Geometry | |
|---|---|---|
| NeDO Cloth | any polygons | a thin sheet that stretches and bends |
| NeDO Softbody | closed polygons | a solid that deforms, filled with tetrahedra |
| NeDO Rigid | closed polygons | a solid that does not deform |

NeDO Rigid makes a body of each value of its Piece Attribute, `name` by default, or of each connected piece. Copy pieces before NeDO Rigid: copies of a marked piece become one body.

### Constraints

#### NeDO Constraints

<img src="media/nodes_constraints.webp" width="100%">

Connects points of cloth, soft bodies and rigid pieces.

| Type | | Works on |
|---|---|---|
| Pin (Soft, Permanent) | holds a point in place | cloth, soft body, rigid (Permanent) |
| Attach | makes a point follow the collider | cloth, soft body → collider |
| Stitch | sews two objects together: the gap goes to 0 | cloth, soft body → cloth, soft body, rigid |
| Glue | holds two objects at the distance they start at | cloth, soft body → cloth, soft body, rigid |
| Struts | adds springs through the inside of one object, to keep its volume | cloth, soft body |
| Surface Struts | adds springs along the surface of one object, to stiffen it | cloth, soft body |
| Pressure | keeps the volume inside a closed cloth | closed cloth |

Stitch with Source on Constraints Input Lines stitches open lines of 2 or 3 points on its Constraints input: the first point onto the second, or onto the spot between the second and third that `stitch_ratio` picks (0 the second, 1 the third).

#### NeDO Joint

<img src="media/nodes_joints.webp" width="69%">

Joins two rigid pieces, or one to the world.

| Type | |
|---|---|
| Ball | lets the pieces turn freely about Anchor |
| Hinge | lets the pieces turn about Axis |
| Slider | lets the pieces slide along Axis |
| Weld | fixes the pieces to each other |
| Distance | keeps Anchor A and Anchor B at the distance they start at |

Piece A and Piece B take a piece by its id, `@nedo_piece=rigid1_3`, or by its name, `@name=door`.

### Pack and Unpack

NeDO Pack and NeDO Unpack are Vellum Pack and Vellum Unpack: use them as in Vellum, to merge several setups' geometry and constraints. 

### Solver

<img src="media/nodes_solver.webp" width="16%">

Two parameters set the solve:

- Substeps: solver steps per frame. it follows the frame rate: by default 300 / FPS, the 1/300 s time step NeDO was trained at (12 at 24 fps, 5 at 60). more substeps are not more accurate and can make it unstable
- Iterations: solver iterations per step. this is the one that trades quality for speed: more for dense cloth, fewer for speed

#### Upstreams

The Solver's Backend parameter picks one of two upstreams.

| Backend | | Simulates |
|---|---|---|
| NeDO | the NeDO authors' own code | cloth, soft bodies |
| NeDO in Newton | the NeDO authors' solver inside the Newton physics engine | cloth, soft bodies, rigid bodies and joints |
| Automatic | NeDO in Newton when the Geometry input has rigid pieces, else NeDO | |

A parameter's tooltip begins with the upstream the parameter comes from: `[NeDO]`, `[NeDO Newton]`, or `[NeDO, NeDO Newton]` for both. No tag means the parameter is this tool's own.

### Viewport States

Select the node and press Enter in the viewport.

- NeDO Solver: grab anything simulated and drag it. the timeline plays while you hold on. the mouse wheel sets the strength
- NeDO Joint: click a piece for Piece A, Shift-click one for Piece B, drag the anchors.

<img src="media/solver_brush.webp" width="49%"> <img src="media/joint_state.webp" width="49%">

## Limits

- two runs of the same scene differ slightly. Deterministic makes them identical, with the NeDO upstream only
- NeDO in Newton: cloth runs 2 to 3 times slower than on NeDO. NeDO has no rigid bodies, so a scene with one rigid piece runs entirely on NeDO in Newton
- NeDO in Newton: a moving collider does not carry rigid bodies along by friction

## Requirements

- Tested on Windows 11, Houdini 22.0.466
- NVIDIA GPU (tested on an RTX 3090 Ti)
- ~5 GB disk

## Install

1. Unzip it into a folder you keep. Houdini loads the tool from there.
2. Close Houdini.
3. Run Install.bat. It sets up its own Python with PyTorch in `.venv`, with Newton and newton-neural, and fetches NeDO with its checkpoint from upstream into `.deps`.

Uninstall.bat unlinks it and deletes the folder if you say so.

## Credits

NeDO is by Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin and Anka He Chen: [code](https://github.com/zhojyu/nedo) (Apache License 2.0), [project page](https://zhoujingyu.com/nedo/), at commit `c9134bf`.  
The NeDO in Newton upstream is [Newton](https://github.com/newton-physics/newton) 1.8.0 and [newton-neural](https://github.com/newton-physics/newton-neural) at commit `c810b38` from its pull request 8 (both Apache License 2.0).

## License

The code in this repository is Apache-2.0, see [LICENSE](LICENSE).  
The pretrained NeDO weights that the installer downloads are for non-commercial / research use only, [according to the NeDO author](https://github.com/zhojyu/nedo/issues/3).
