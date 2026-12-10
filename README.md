# NeDO Houdini

A Houdini implementation for [Neural Deformable Optimizer (NeDO)](https://github.com/zhojyu/nedo).

One SOP node. Cloth and a collider go in, and NeDO simulates the cloth on your GPU as the timeline plays.

<table>
<tr>
<td width="50%"><video src="https://github.com/user-attachments/assets/e1495f9d-92da-4386-8cbc-7e7057e4a8f2"></video></td>
<td width="50%"><video src="https://github.com/user-attachments/assets/92c08aea-6938-4b34-825f-c186508726b5"></video></td>
</tr>
</table>

## Demos

Some of these example scenes are in `examples/demos.hip`.

<img src="media/01_layers_on_sphere.webp" width="24%"> <img src="media/03_drape_pighead.webp" width="24%"> <img src="media/06_resolution_res_5k.webp" width="24%"> <img src="media/07_squishy_pighead.webp" width="24%"> 

<img src="media/04_sewn_layers_electra.webp" width="24%"> <img src="media/09_sewn_characters_capybara.webp" width="24%"> <img src="media/09_sewn_characters_electra.webp" width="24%">

<img src="media/02_twist.webp" width="24%"> <img src="media/08_soft_toys.webp" width="24%">
<img src="media/10_toy_pile.webp" width="24%">

## Requirements

- Tested on Windows 11, Houdini 22.0.466
- NVIDIA GPU (tested on an RTX 3090 Ti)
- ~5 GB disk

## Install

1. Unzip it into a folder you keep. Houdini loads the tool from there.
2. Close Houdini.
3. Run Install.bat. It sets up its own Python with PyTorch in `.venv`, and fetches NeDO with its checkpoint from upstream into `.deps`.

Uninstall.bat unlinks it and deletes the folder if you say so.

## Use

NeDO Solver is in SOPs, under NeDO in the Tab menu. Wire the cloth into the first input and the collider into the third. The first frame starts the solver service and loads NeDO (a few seconds longer the very first time).

### Inputs

- first input: the cloth. polygons, or tetrahedra (Solid Conform) for a soft solid
  - it starts from its shape at Start Frame, clear of the collider
  - the number of points must not change from frame to frame
  - `Pin Group`: points that follow the input. animate the input to move them
  - `Attach Group`: points pulled toward the input by springs
  - `rest` point attribute: the rest shape. without it, the shape at Start Frame
  - `v` point attribute: the start velocity
  - `tet_density` and `tet_stiffness_scale` primitive attributes: density and stiffness per tetrahedron
- second input: stitches, optional. open lines of 2 or 3 points, read at Start Frame
  - their point numbers are the cloth's point numbers
  - a line of 2 points pulls its first point onto its second point
  - a line of 3 points pulls its first point onto a spot on the straight line from its second point to its third point
     - the `stitch_ratio` primitive attribute picks that spot: 0 is the second point, 1 is the third point, 0.5 is halfway between them. without the attribute it is 0
  - Vellum Constraints makes them: set it to Stitch Points with Use Closest Primitive off and wire in its second output. its other constraints are skipped
- third input: the collider, optional. polygons
  - it should be closed: near holes the solver can mistake inside for outside
  - the number of points must not change from frame to frame
  - `Exclude Group`: polygons the cloth does not collide with

### Outputs

- the first output is the simulated cloth
- the second output is the collider. with Body Motion on it is the collider as the solver moved it

### Parameters

The parameters are NeDO's own, with its names in brackets and its defaults.  
Every parameter is read at Start Frame and kept for the run. the two contact stiffnesses can be keyframed.

| Parameter | |
|---|---|
| **Solver** | |
| Iterations (iterations) | per step. dense cloth wants more |
| Initialization (initialization) | the guess each step starts from. Inertial keeps going at the velocity, Gravity adds a step of gravity, Adaptive adds as much of it as the point sped up downward last step |
| CUDA Graph (cuda_graph) | faster. turn it off only to look into a problem |
| Deterministic | same result every run, bit for bit. several times slower |
| Compute Energy (compute_energy) | writes the energy terms as `energy_*` detail attributes |
| **Cloth** | |
| Density (density) | mass per area, kg/m² |
| Stretch (tri_ke), Area (tri_ka) | stretch and area stiffness, N/m |
| Bend (edge_ke) | bend stiffness |
| **Solid** | |
| Density (tet_density) | mass per volume, kg/m³ |
| Young's Modulus (young_modulus) | stiffness, Pa |
| Poisson Ratio (poisson_ratio) | how much the solid keeps its volume. below 0.5 |
| Lame Shift (lame_shift) | NeDO's shifted Lamé parameter. on by default |
| **Physics** | |
| Substeps | solver steps per frame. 12 at 24 fps is about the 300 Hz NeDO was trained at |
| Gravity (gravity) | along -Y, m/s² |
| Damping Rate (damping_rate) | slows everything down, per second |
| Friction (friction) | against the collider |
| Cloth Friction (cloth_friction) | between the cloth and itself. off uses Friction |
| Friction Epsilon (friction_eps) | speed below which friction holds, m/s |
| **Contact** | |
| Collider Radius (body_contact_radius), Collider Stiffness (body_contact_stiffness) | contact with the collider |
| Cloth Radius (cloth_contact_radius), Cloth Stiffness (cloth_contact_stiffness) | contact between cloth layers |
| Exclude Group | collider primitives the cloth doesn't collide with. their points still move |
| DAT (dat), Reuse Contacts (reuse_contacts), DAT Gamma (dat_gamma) | NeDO's intersection-free stepping |
| Query Radius (query_radius) | how far contacts are looked for, m |
| Filter Rings (filter_rings) | neighbors this many edges away never collide |
| Rest Exclusion Radius (rest_exclusion_radius) | solids: pairs this close at rest never collide |
| **Constraints** | |
| Pin Group | points that follow the cloth input |
| Prescribe Pins (prescribe_pins) | move pins to their targets before each step |
| Stitch Stiffness (stitch_stiffness) | stiffness of the stitches |
| Attach Group, Attachment Stiffness (attachment_stiffness) | points pulled toward the cloth input by springs. stiffness 0 turns them off |
| **Body Motion** | |
| Body Motion (body_motion) | solves the collider with the cloth, so the cloth can hold it back. ignores Prescribe Pins and CUDA Graph. pins hold to about a millimeter. attached points still aim at the cloth input, where upstream's own driver aims them at the held-back collider. keyframes on the contact stiffnesses have no effect |
| Refresh Interval (refresh_interval), Self Contact (self_contact), Pair Contact Stiffness (pair_contact_stiffness), Pair Contact Radius (pair_contact_radius) | its contact settings |
| **Advanced** | |
| Edge Epsilon (edge_eps), VT Buffer Size (vt_buffer_size), EE Buffer Size (ee_buffer_size), Grid Row Reserve (grid_row_reserve), Graph Pair Reserve (graph_pair_reserve) | contact search limits. off is NeDO's default |

The node does not stop a solve that goes bad, it shows what the solver gives. The usual cause is cloth inside the collider at the start frame.

## Limits

- one material per node. no wind
- the collider can't change topology, and should be closed
- two runs of the same scene are close but not identical, unless Deterministic is on
- Windows and NVIDIA only

## Credits

NeDO is by Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin and Anka He Chen: [code](https://github.com/zhojyu/nedo) (Apache License 2.0), [project page](https://zhoujingyu.com/nedo/). The installer fetches NeDO, including its pretrained checkpoint, from upstream at commit `50b39c7`.

## License

Apache-2.0, see [LICENSE](LICENSE).
