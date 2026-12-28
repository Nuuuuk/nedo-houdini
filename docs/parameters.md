# Parameters

<details>
<summary><b>NeDO Cloth</b></summary>

| Label | Name | Tooltip |
|---|---|---|
| Density | `density` | [NeDO, NeDO Newton] Mass per area, in kg/m^2. Written to the float point attribute cloth_density. |
| Stretch Stiffness | `stretch` | [NeDO, NeDO Newton] Stretch stiffness in N/m. The area stiffness is twice this. Written to the float point attribute cloth_stiffness_scale as a multiple of 10 N/m. |
| Bend Stiffness | `bend` | [NeDO, NeDO Newton] Bend stiffness. Written to the float point attribute cloth_bend_scale as a multiple of 0.001. |

</details>

<details>
<summary><b>NeDO Softbody</b></summary>

| Label | Name | Tooltip |
|---|---|---|
| Tetrahedralize | `tetrahedralize` | Fills the closed mesh with tetrahedra. Turn it off when the input is tetrahedra already. |
| Max Tet Scale | `maxtetscale` | How large a tetrahedron may get. Smaller is finer and slower. Grayed out with Tetrahedralize off. |
| Young's Modulus | `young_modulus` | [NeDO, NeDO Newton] Stiffness in Pa. 1e4 is jelly, 1e5 soft rubber; from 1e7 the piece keeps its shape like a rigid body. Written to the float primitive attribute young_modulus on tetrahedra. |
| Density | `density` | [NeDO, NeDO Newton] Mass per volume, in kg/m^3. Written to the float primitive attribute tet_density on tetrahedra. |

</details>

<details>
<summary><b>NeDO Rigid</b></summary>

| Label | Name | Tooltip |
|---|---|---|
| Group | `group` | The points or primitives to make rigid, as a group or pattern. Empty is everything but tetrahedra. They get the integer point attribute nedo_rigid. |
| Piece Attribute | `pieceattrib` | A string or integer point or primitive attribute: points of one value are one body, even when they lie apart. Without it, or where its value is empty, each connected piece is a body. Each point gets its piece's id in the string point attribute nedo_piece: this node's name and the value, as rigid1_door or rigid1_0. Copy pieces before this node, not after: copies made after it become one body. |
| Density | `density` | [NeDO Newton] Mass per volume, in kg/m^3. Written to the float point attribute rigid_density. |
| Friction | `friction` | [NeDO Newton] Friction coefficient of the piece. Between two shapes it is the geometric mean of theirs. Written to the float point attribute rigid_friction. |

</details>

<details>
<summary><b>NeDO Constraints</b></summary>

| Label | Name | Tooltip |
|---|---|---|
| Type | `constrainttype` | What the node makes: primitives on the Constraints output with a string primitive attribute type of nedo_pin, nedo_attach, nedo_stitch, nedo_distance (Glue and both Struts) or nedo_pressure. With NeDO in Newton, Stitch, Glue and Struts between two rigid pieces are left out: join those with NeDO Joint. |
| Group | `group` | The points of the first input to constrain, as a point group or pattern. Empty is all of them. |
| Show Guide Geometry | `showguide` | Draws the constraints this node makes in the viewport. |
| Source | `stitchsource` | Search Target Group stitches Group points to Target Group points within Max Distance. Constraints Input Lines stitches along every open line of 2 or 3 points without a type on the Constraints input: its first point to the second, or to the place between the second and third at its float primitive attribute stitch_ratio. |
| Target Group | `targetgroup` | What Group is tied to: for Attach a primitive group of the collider, else a point group of the first input. Empty is all of it. |
| Define Pieces | `piecemode` | How pieces are told apart: by Piece Attrib, or by what is connected. Glue ties points of different pieces, Struts brace each piece from inside, Pressure keeps each piece's volume. |
| Piece Attrib | `pieceattrib` | The integer or string point or primitive attribute whose values tell the pieces apart. |
| Max Distance | `maxdist` | Only points within this distance of the target are attached or stitched, in meters. Off has no limit. |
| Rest Length Scale | `stretchrestscale` | Scales each constraint's start length, or for Pressure the start volume, to give its rest value. 1 keeps the start shape. Written to the float primitive attribute restlength, for Pressure restscale. |
| Min Search Dist | `glue_minradius` | Points closer than this are not glued, in meters. |
| Max Search Dist | `glue_radius` | The farthest a point looks for points to glue to, in meters. |
| Max Search Points | `glue_numpt` | The most nearby points looked at as candidates to glue each point to. |
| Search Preference | `glue_searchpref` | Whether the nearest or the farthest candidates are taken first. Farthest usually needs more Max Search Points. |
| Constraints Per Point | `glue_constraintsperpt` | How many glue constraints each point gets. |
| Detach Point Chance | `glue_point_chance` | The chance, 0 to 1, that a pair of points is left unglued. |
| Seed | `glue_seed` | Random seed for Detach Point Chance. |
| Max Strut Length | `strut_maxlen` | The longest strut made, in meters. It has to reach across the piece; very long struts can cause artifacts. |
| Direction Attribute | `strut_dirattrib` | The vector point attribute each point looks along for the other side of its piece. Off uses the surface normal. |
| Invert Normals | `strut_invertnormal` | Flips the direction struts look along. Use it for geometry with reversed normals. |
| Test Normals | `strut_testnormals` | Keeps a strut only where the surface it reaches is hit from inside, by its normal. |
| Direction Jitter | `strut_jitter` | Varies each strut's direction at random by this much, so the struts do not all run parallel. |
| Constraints Per Point | `strut_constraintsperpt` | The most struts each point gets. |
| Detach Point Chance | `strut_point_chance` | The chance, 0 to 1, that a point gets no strut. |
| Seed | `strut_seed` | Random seed for Direction Jitter and Detach Point Chance. |
| Ray Offset | `strut_rayoff` | How far off its own surface each strut's search starts, in meters, so that it does not hit the surface it starts from. |
| Neighbor Distance | `neighbordist` | How many edges apart the two ends of each surface strut are. |
| Triangulation | `triangulation` | How faces are split into triangles before the struts are made. None leaves them, Regular splits them all the same way, Alternating varies the split from quad to quad. |
| Pin Type | `pintype` | Permanent holds each point where the first input has it, animated or not. Soft pulls it there with Stiffness. On a rigid piece Soft holds as Permanent does. |
| Stiffness | `pin_stiffness` | [NeDO, NeDO Newton] How hard each point is pulled toward its place on the first input, in N/m. Written to the float primitive attribute stiffness. Not used on a rigid piece, which holds by the Solver's Joint Stiffness. |
| Stiffness | `attach_stiffness` | [NeDO, NeDO Newton] How hard each point is pulled toward its place on the collider, in N/m. Written to the float primitive attribute stiffness. Not used on a rigid piece, which holds by the Solver's Joint Stiffness. |
| Stiffness | `stitch_stiffness` | [NeDO, NeDO Newton] How hard stitched points are pulled together, in N/m. Written to the float primitive attribute stiffness. |
| Stiffness | `distance_stiffness` | [NeDO, NeDO Newton] Stiffness of each glue or strut constraint, in N/m. Above about 10000 the solver does not meet it reliably. Written to the float primitive attribute stiffness. With NeDO in Newton a constraint to a rigid piece holds its point where it starts, whatever its length. |
| Stiffness | `pressure_stiffness` | [NeDO, NeDO Newton] Stiffness of each piece's volume, in Pa. Written to the float primitive attribute stiffness. |

</details>

<details>
<summary><b>NeDO Joint</b></summary>

### Above the list

| Label | Name | Tooltip |
|---|---|---|
| Show Guide Geometry | `showguide` | Draws the joints while the node is selected. Purple is Piece A, orange Piece B, cyan the joint's own shape, pink a start outside the limits, red a joint that is not made. |
| Fill from Input | `fill` | Makes a list entry for each point of the fourth input, Joint Points, then disconnects it. P is the anchor. Point attributes named as the entries' parameters give the rest: jointtype (string: ball, hinge, slider, weld, distance) and piecea (string) are needed, for a Distance anchorb (3 numbers) too. Optional, with the parameters' defaults: enable, name (string), pieceb (string), axis (3), uselimit, anglelimit (2), positionlimit (2), lengthlimit (2), drive, targetangle, targetposition, drivestiffness, drivedamping, collide, one number each unless marked. |
| Joints | `joints` | The number of joints in the list. |

### Joints (each entry of the list)

| Label | Name | Tooltip |
|---|---|---|
| Enable | `enable#` | [NeDO Newton] On, the joint holds. Can be keyframed. Turned on again, a joint pulls its anchors together at once: turn it on where they are close. |
| Joint | `title#` | The joint's type and its pieces, as the header shows them. |
| Name | `name#` | A name of your own, shown in the header and on the joint's tag in the viewport. |
| Current | `current#` | Makes this the joint the guide shows bright and the viewport's handles, clicks and keys edit. One joint is current at a time. |
| Joint Type | `jointtype#` | [NeDO Newton] Ball turns every way about Anchor. Hinge turns about Axis through Anchor. Slider moves along Axis. Weld holds the two pieces as they start. Distance keeps Anchor and Anchor B as far apart as they start, or within Min/Max Length Scale times that. |
| Piece A | `piecea#` | [NeDO Newton] The one rigid piece that turns or moves relative to Piece B. A group field: @nedo_piece=rigid1_3 names the piece NeDO Rigid gave that id, @name=door one by its name, primitive or point numbers the piece they are on. It has to name exactly one piece, or the joint is not made. Numbers change when the geometry upstream changes; an id or a name does not. |
| Piece B | `pieceb#` | [NeDO Newton] The other rigid piece, named as Piece A is. Empty is the world. Swapping Piece A and Piece B flips the sign of the angle or position, the limits and the target. |
| Anchor | `anchor#` | [NeDO Newton] Where the joint is, in world space at the start frame. It may lie off the pieces. The button puts it at the center of the pieces' bounding boxes. Keep a heavy piece's mass in kg times its distance from the anchor in m below about Joint Stiffness / 500, or it tilts. |
| Anchor B | `anchorb#` | [NeDO Newton] A Distance's other end, on Piece B or in the world without one, in world space at the start frame. |
| Axis | `axis#` | [NeDO Newton] What a Hinge turns about, right-handed, or a Slider moves along, in world space at the start frame. Flipping it flips the sign of the angle or position, the limits and the target. |
| Limit | `uselimit#` | [NeDO Newton] Keeps a Hinge's angle, a Slider's position or a Distance's length between Min and Max. Off, a Distance keeps the length it starts at. Turned on, a Hinge's or a Slider's range that does not hold where the joint starts is moved there, its width kept. A joint that starts outside its limits is pulled to the nearest. |
| Min/Max Angle | `anglelimit#` | [NeDO Newton] Degrees from Piece A's line to Piece B's, right-handed about Axis; each line runs from Anchor to the middle of its piece's bounding box. Two bars end to end read 180, so 135 to 225 lets them bend 45 degrees each way. To the world it is Piece A's turn from where it starts, 0. |
| Min/Max Position | `positionlimit#` | [NeDO Newton] Meters along Axis that Piece A may travel from where it starts, 0, relative to Piece B. |
| Min/Max Length Scale | `lengthlimit#` | [NeDO Newton] Multiples of the length Anchor and Anchor B start apart. 0 to 1 lets the joint shorten freely and not get longer than it starts, as a rope. |
| Drive | `drive#` | [NeDO Newton] A spring that pulls a Hinge toward Target Angle or a Slider toward Target Position. |
| Target Angle | `targetangle#` | [NeDO Newton] The angle the drive pulls toward, in degrees, counted as Min/Max Angle count. Can be keyframed. |
| Target Position | `targetposition#` | [NeDO Newton] The position the drive pulls toward, in meters along Axis from where Piece A starts, 0. Can be keyframed. |
| Drive Stiffness | `drivestiffness#` | [NeDO Newton] Stiffness of the drive, in N m/rad for a Hinge and N/m for a Slider. |
| Drive Damping | `drivedamping#` | [NeDO Newton] Damping of the drive, in N m s/rad for a Hinge and N s/m for a Slider. |
| Collide Joined Pieces | `collide#` | [NeDO Newton] On, the two joined pieces collide with each other. A joint to the world always collides with the ground and the collider. Grayed out with Piece B empty. |

</details>

<details>
<summary><b>NeDO Solver</b></summary>

###

| Label | Name | Tooltip |
|---|---|---|
| Reset | `reset` | Discards the simulation. The next cook starts over from Start Frame. |
| Start Frame | `startframe` | The frame the simulation starts at. The inputs and every parameter that cannot be keyframed are read at this frame. |

### Solver

| Label | Name | Tooltip |
|---|---|---|
| Backend | `backend` | The solver to run. NeDO simulates cloth and soft bodies. NeDO in Newton also simulates the rigid pieces a NeDO Rigid marks. Automatic takes NeDO in Newton when the first input has rigid pieces, else NeDO. Parameters the solver in use does not have are grayed out. |
| Time Scale | `timescale` | Simulated time per frame, in frames. 0.5 is half speed: the same substeps, each half as long. |
| Substeps | `substeps` | Solver steps per frame. The default gives the 1/300 s time step NeDO was trained at. More substeps are not more accurate with NeDO and can make it unstable. |
| Iterations | `iterations` | [NeDO, NeDO Newton] Solver iterations per step. |
| Joint Stiffness | `joint_stiffness` | [NeDO Newton] How hard joints, pins and attachments on rigid pieces hold, and how hard a Hinge or a Slider stops at its limits, in N/m and N m/rad. Keep it below about 1e5 times the mass in kg of the lightest piece on a joint. |
| Joint Damping | `joint_damping` | [NeDO Newton] Damping of joints and pins on rigid pieces, in N s/m and N m s/rad. 0 is none. Twice the square root of Joint Stiffness times a piece's mass in kg stops it without bobbing. |

### Solver > Collisions

| Label | Name | Tooltip |
|---|---|---|
| Ground Plane | `useground` | Adds a ground to collide with, facing +Y, at Ground Position. |
| Ground Position | `groundpos` | A point on the ground. With NeDO the ground is a box 100 m wide. With NeDO in Newton it is endless, so only the height counts. Grayed out with Ground Plane off. |
| Collider Radius | `body_contact_radius` | [NeDO, NeDO Newton] Distance kept from the collider, in meters. With NeDO in Newton both sides of a contact keep it, so everything rests twice this far from the ground, the collider and rigid pieces. |
| Collider Stiffness | `body_contact_stiffness` | [NeDO, NeDO Newton] Stiffness of contact with the collider. With NeDO it can be keyframed, but not with Body Motion on. With NeDO in Newton it is read at the start frame and also used against rigid pieces. |
| Cloth Radius | `cloth_contact_radius` | [NeDO, NeDO Newton] Distance cloth and soft bodies keep from themselves and from each other, in meters. |
| Cloth Stiffness | `cloth_contact_stiffness` | [NeDO] Stiffness of contact of cloth and soft bodies with themselves and each other. Can be keyframed, but not with Body Motion on. |
| Exclude Group | `excludegroup` | Primitives of the Collider input left out of contact, as a primitive group or pattern. Their points still move with the collider. |

### Forces

| Label | Name | Tooltip |
|---|---|---|
| Gravity | `gravity` | [NeDO, NeDO Newton] Gravity in m/s^2, along -Y. |
| Built-in Wind | `wind` | The wind's direction. Its velocity is this times Built-in Wind Speed, in m/s. Can be keyframed. It moves cloth and soft bodies, not rigid pieces, and needs Built-in Wind Drag above 0. |
| Built-in Wind Speed | `windspeed` | Multiplies Built-in Wind to give the wind's velocity, in m/s. Can be keyframed. |
| Built-in Wind Drag | `winddrag` | How fast each point's velocity goes toward the wind's, per second. Does nothing without wind. |
| Damping Rate | `damping_rate` | [NeDO] Velocity damping per second. |

### Forces > Friction

| Label | Name | Tooltip |
|---|---|---|
| Friction | `friction` | [NeDO, NeDO Newton] Friction coefficient against the collider and the ground. |
| Cloth Friction | `cloth_friction` | [NeDO] Friction coefficient between cloth and itself. Off uses Friction. |
| Friction Epsilon | `friction_eps` | [NeDO, NeDO Newton] Sliding speed below which friction is smoothed, in m/s. |

### Advanced > Solver

| Label | Name | Tooltip |
|---|---|---|
| Checkpoint | `checkpoint` | [NeDO] The trained network: one of NeDO's checkpoints from the menu, or the path of a .pt file of your own. Empty uses the default one. |
| Initialization | `initialization` | [NeDO, NeDO Newton] The guess each step starts from. Inertial keeps going at the velocity, Gravity adds a step of gravity, Adaptive adds as much of it as the point sped up downward in the last step. |
| Prescribe Pins | `prescribe_pins` | [NeDO] Moves pins to their targets before each step. Grayed out with Body Motion on. |
| CUDA Graph | `cuda_graph` | [NeDO] Runs each step as a recorded CUDA graph, which is faster. Turn it off only to look into a problem. Grayed out with Body Motion on. |
| Compile Network | `compile_network` | [NeDO Newton] Compiles the network. Frames are faster, each start takes about 5 s longer, and 10 to 30 s longer the first time a new number of points runs. |
| Deterministic | `deterministic` | [NeDO] Gives bit-identical results on every run, and is much slower. Works only with Backend set to NeDO: on Automatic it is off, whichever solver that takes. |
| Compute Energy | `compute_energy` | [NeDO] Writes the solver's energy terms as float detail attributes named energy_ and the term. |

### Advanced > Contact

| Label | Name | Tooltip |
|---|---|---|
| DAT | `dat` | [NeDO] Limits how far points move in a step so that it stays free of intersections. |
| Full Surface Contact | `full_surface` | [NeDO Newton] Cloth and soft bodies meet the collider, the ground and rigid pieces with their edges and faces too, not with their points alone, so the edge of a box does not come through coarse cloth. A frame takes 2 to 4 times as long against a mesh. |
| Self Contact Detector | `self_contact_detector` | [NeDO Newton] How cloth finds its contacts with cloth. Hash Grid is faster, the more so the more points; one very large triangle slows it. BVH is Newton's own. Soft bodies alone always use BVH. |
| Reuse Contacts | `reuse_contacts` | [NeDO] Keeps the contacts found from one step to the next instead of searching anew each step. Grayed out with DAT off. |
| DAT Gamma | `dat_gamma` | [NeDO, NeDO Newton] The part, below 1, of the safe distance a point may move in a step. With NeDO in Newton each side of a contact moves at most half of this times Query Radius between contact searches. With NeDO it is grayed out with DAT off. |
| Query Radius | `query_radius` | [NeDO, NeDO Newton] How far contacts are searched for, in meters. With NeDO in Newton it also caps the speed of cloth and soft bodies: about 5 m/s at 0.02 and 10 m/s at 0.04 with 12 substeps and 8 or more Iterations. Raise it for fast cloth; a smaller one is faster. |
| Filter Rings | `filter_rings` | [NeDO, NeDO Newton] Points this many edges apart or fewer never collide with each other. |
| Rest Exclusion Radius | `rest_exclusion_radius` | [NeDO, NeDO Newton] Pairs closer than this at rest never collide, in meters. With NeDO it applies to soft bodies only. |
| Edge Epsilon | `edge_eps` | [NeDO, NeDO Newton] Two edges closer to parallel than this count as parallel where contact between edges is found. |
| VT Buffer Size | `vt_buffer_size` | [NeDO] The most point-triangle contacts kept per point. Off leaves it to the solver. |
| EE Buffer Size | `ee_buffer_size` | [NeDO] The most edge-edge contacts kept per edge. Off leaves it to the solver. |
| Grid Row Reserve | `grid_row_reserve` | [NeDO] Room the contact search starts with: point-triangle contacts per point, then edge-edge contacts per edge. Off leaves it to the solver. |
| Graph Pair Reserve | `graph_pair_reserve` | [NeDO] Contact pairs the CUDA graph keeps room for at least: point-triangle pairs, then edge-edge pairs. Off leaves it to the solver. |

### Advanced > Soft Bodies

| Label | Name | Tooltip |
|---|---|---|
| Poisson Ratio | `poisson_ratio` | [NeDO, NeDO Newton] How strongly soft bodies keep their volume, below 0.5. One value for all soft bodies of the solve. |
| Lame Shift | `lame_shift` | [NeDO, NeDO Newton] Adds the shear modulus mu to the Lame parameter lambda of soft bodies. |

### Advanced > Body Motion

| Label | Name | Tooltip |
|---|---|---|
| Body Motion | `body_motion` | [NeDO] Solves the collider together with the cloth, so the cloth can push it back. Needs a collider. Ignores Prescribe Pins and CUDA Graph. |
| Refresh Interval | `refresh_interval` | [NeDO] Solver iterations after which contacts between cloth and collider are searched for again. Off does not search again on a count. Grayed out with Body Motion off. |
| Self Contact | `self_contact` | [NeDO] The collider collides with itself too. Grayed out with Body Motion off. |
| Pair Contact Stiffness | `pair_contact_stiffness` | [NeDO] Stiffness of an added penalty contact between cloth and collider. 0 is none. Grayed out with Body Motion off. |
| Pair Contact Radius | `pair_contact_radius` | [NeDO] Contact distance of Pair Contact Stiffness, in meters. Off uses Collider Radius. Grayed out with Body Motion off. |

### Visualize

| Label | Name | Tooltip |
|---|---|---|
| Show Collision | `showcollision` | Draws the collider and the ground in the viewport. The ground is drawn 10 m wide. |

</details>
