# Single pick and place

## Expert single-pick-and-place sequence

The scripted expert uses inverse kinematics (IK) to generate joint targets for the gripper's tool center point (TCP). The same scene initialization is used for collection and policy rollout.

| Phase | Movement |
|---|---|
| Home | Reset the arm directly to its home pose, hold until the TCP settles, and verify the joint positions. Check for overlap with the robot before spawning cubes. |
| Approach | Move along one continuous IK trajectory to 55–70 mm above the cube center depending on its distance from the robot base, opening and orienting the gripper during the movement. |
| Descend | Move vertically to 10 mm above the cube center. |
| Grasp | Close the gripper around the cube. |
| Lift | Raise the cube, retracting toward the base when the arm is extended. Check the actual cube bottom clearance and attempt recovery if needed. |
| Transfer | Move continuously toward a point above the tray center, gaining measured rim clearance before crossing. Begin descent within 10 mm of the tray center once the cube footprint is safely inside and the rise has finished. Abort if the cube leaves the safe interior during descent. |
| Release | Open the gripper partially to drop the cube just above the tray floor. |
| Retreat | Lift the open gripper vertically until its tips clear the rim, then return home and verify placement. |

## Motion settings

Task-specific settings are in [`tasks/single_pick_and_place/config.py`](config.py). Heights and distances are in meters in the code.

| Setting | Current value | Purpose |
|---|---:|---|
| `APPROACH_HEIGHT` | 0.07 | Maximum approach TCP height above the cube center. |
| `MIN_APPROACH_HEIGHT` | 0.055 | Minimum approach TCP height above the cube center. |
| `APPROACH_HEIGHT_START_RADIUS` | 0.265 | Begin lowering the approach height and increasing approach tolerances beyond this horizontal cube distance from the robot base. |
| `APPROACH_POSITION_TOLERANCE` | 0.007 | Approach position tolerance at close distances. |
| `MAX_APPROACH_POSITION_TOLERANCE` | 0.010 | Maximum approach position tolerance at full extension. |
| `MAX_APPROACH_ORIENTATION_TOLERANCE` | 15 degrees | Maximum approach orientation tolerance at full extension. |
| `APPROACH_HEIGHT_END_RADIUS` | 0.32 | End radius for normalized approach distance. |
| `APPROACH_HEIGHT_REDUCTION_RATE` | 1.1 | Initial multiplier for the rate of approach height reduction. |
| `APPROACH_HEIGHT_REDUCTION_ACCELERATION` | 0.5 | Additional reduction multiplier proportional to normalized approach distance. |
| `GRASP_HEIGHT` | 0.01 | Grasp TCP height above the cube center. |
| `LIFT_RETRACTION_START_RADIUS` | 0.18 | Begin inward retraction beyond this distance from the robot base. |
| `LIFT_RETRACTION_FULL_RADIUS` | 0.26 | Reach maximum retraction at this distance. |
| `LIFT_RETRACTION_RATE` | 0.5 | Initial multiplier for inward retraction. |
| `LIFT_RETRACTION_ACCELERATION` | 0.5 | Additional retraction multiplier proportional to normalized base distance. |
| `MAX_LIFT_RETRACTION` | 0.04 | Maximum inward movement during the initial lift. |
| `LIFT_CLEARANCE_TARGET` | 0.05 | Desired cube-bottom height above the table. |
| `MIN_CUBE_TABLE_CLEARANCE` | 0.04 | Minimum measured cube-bottom height required before moving toward the tray. |
| `LIFT_RECOVERY_ATTEMPTS` | 2 | Maximum additional lift attempts when the initial lift reaches its TCP target but cube clearance is insufficient. |
| `LIFT_RECOVERY_MAX_RETRACTION` | 0.02 | Maximum inward retraction per recovery attempt. |
| `TRAY_RIM_CLEARANCE` | 0.006 | Required clearance above the tray rim during crossing. |
| `TRAY_TRANSFER_MARGIN` | 0.015 | Extra transfer clearance for tracking error. |
| `TRAY_DESCENT_START_RADIUS` | 0.010 | Maximum cube XY distance from tray center to start descent. |
| `RELEASE_CUBE_CLEARANCE` | 0.005 | Desired gap between the cube bottom and tray floor at release. |
| `RELEASE_GRIPPER_OPEN` | 40 degrees | Partial opening for release. |
| `RETREAT_LIFT_HEIGHT` | 0.04 | Minimum vertical TCP movement before returning home. |

Shared IK settings are in [`core/config.py`](../../core/config.py). Cartesian movements use a default position tolerance of 5 mm and orientation tolerance of 10 degrees. Approach tolerances increase linearly from 7 to 10 mm and 10 to 15 degrees over the horizontal base distance range 0.265 to 0.32 m. All movements require TCP speed at or below 10 mm/s for three consecutive steps. The simulation runs at 30 control steps per second. Increased joint damping and smooth trajectory progression help reduce shaking at phase transitions.

## Debug failed placements

From the project root with `so101-isaac` active, use a fixed target position to reproduce a difficult spawn, and enable approach-to-descent logging:

```bash
python -m data_collector.collector --task single-pick-and-place \
    --target-position 0.279 0.0 --episodes 1 --max-attempts 1 \
    --log-grasp-handoff
```

The log includes TCP tracking error, velocity, and cube displacement during approach. Failed attempts also record the failure reason and requested and settled cube positions in `metadata.json`. The rectangular spawn bounds define candidate positions, and successful IK and collision-free placement still depend on the actual robot workspace. Earlier physics tests found successful close, middle, and far-center placements and approach timeouts at some far positive-Y positions. Recheck these positions after changes to the scene or motion settings.
