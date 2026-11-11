"""The outdoor GPS mission stack: carrot-following polar control, nothing learned in the loop.

Why. The replay of mission_wuhan_hard ran every recorded tick through the
controller under steering_source=plan and =carrot and got the same oscillation
to the decimal. The model's applied deviation had median 0.0 deg -- the 8 deg
deadzone swallowed it. It was not steering. Taking it out also frees the GPU
for the free-space profile (85 ms alone vs 205 ms sharing the device).

Layers:

    erc_bridge        erc_data_node, erc_screenshot_node, erc_control_node,
                      erc_status_node (read-only latency instrumentation)
    erc_static_map    erc_static_map_node, erc_astar_planner_node
    erc_controller     carrot_controller_node
    erc_perception    free_space_node, SHADOW  (arg perception, default true)
    erc_localization  localization_global.launch.py

Arguments:

    perception:=true|false     run erc_perception's free-space profile. Shadow:
                               it only publishes /erc/free_space for the bag.
    obstacle_mode:=height|contact  how that profile decides what is an obstacle.
                               contact: segmentation + ground contact, against the
                               far-tree phantoms of parks (erc_perception
                               free_space_node docstring). Needs transformers in
                               .venv-depth.
    depth_backend:=da3|unidepth  depth model of that profile. unidepth: UniDepthV2,
                               no far compression (mission_carrot_unidepth.launch.py
                               sets it). Needs ~/lsdc/erc-omni-vla/.venv-unidepth.
    drop_detection:=false|true  (unidepth) also report where the ground ends
                               abruptly -- raised edges, stairs going down -- as
                               an obstacle. Stops at the top of descents and
                               hills too: for parks/plazas, not rolling grass.
    height_grid:=false|true   (unidepth) free_space_node's 2.5D grid (erc_perception height_grid.py, 3-nov):
                               publishes /erc/height_cells and makes /erc/free_space the profile the grid
                               implies -- no phantom at the foot of a ramp, and where the floor stops
                               showing (a drop) reads as an obstacle, so leave drop_detection false. Run
                               checkpoint_controller_node with -p map_source:=cells to map the cells.
    debug_images:=true|false  (default true) free_space_node also publishes what it saw, for Foxglove:
                               /erc/perception/overlay/compressed (the ground green, obstacles red) and
                               /erc/perception/depth/compressed (distance along the ground)
    obstacle_stop:=false|true  let carrot_controller_node BRAKE when that
                               profile sees something close straight ahead.
                               Brakes, never steers -- see its docstring. Needs
                               perception:=true. Never run in the field yet.
    drive_mode:=polar|reactive  carrot_controller_node's drive. reactive: steers on the
                               free-space profile towards the carrot while it moves
                               (reactive_drive.py; the team's own Mini+, which turns while
                               driving); replaces obstacle_stop / obstacle_sidestep.
                               Needs perception:=true; with checkpoint_controller_node
                               local_replan:=true (a long obstacle across the route needs
                               the A* detour: rover_simulation/reactive_check.py).
    pivot_exit_deg:=20  k_w_moving:=0.45  blocked_switch_m:=0.5   (drive_mode reactive) the turning of
                               mission_galileo_1106_* (11-nov): a turn in place goes on until the bearing is
                               within pivot_exit_deg (70: none, the pivot <-> drive chatter of 6-nov); the
                               moving yaw gain measured on the Galileo plaza (indoors 1.1); in 'blocked' the
                               other side needs this much more room before the turn reverses (0: never held).
    obstacle_sidestep:=false|true  instead of stopping for good: brake, turn ~60
                               deg in place (route's side if open), advance 1.3 m,
                               back to the carrot. Replaces obstacle_stop.
                               Needs perception:=true. Never run in the field.
    foxglove:=true|false       also start foxglove_bridge on 127.0.0.1:foxglove_port (8766): forward the
                               port (ssh -L 8766:127.0.0.1:8766 ...) and open ws://localhost:8766 as
                               "Foxglove WebSocket"; layout share/erc_controller/foxglove/gps_mission.json
                               (map with the checkpoints, the fixes and the carrot; local map; camera).
                               The raw camera images are not offered: /erc/front_camera/compressed.
    mission_url:=<url>         /checkpoints-list the map's checkpoints are read from (erc_bridge
                               mission_checkpoints_node; read-only). Default local_mission_server's
                               http://localhost:8001/checkpoints-list; the competition SDK: :8000.
                               mission_markers:=false leaves it out.
    visual_heading:=true|false  SHADOW heading with the camera's yaw rate filling the gyro's gaps
                               (erc_perception visual_yaw_node -> /erc/visual_imu, and a second
                               heading_node, gyro_gps, on it -> /erc/heading_visual*). Nothing drives
                               on it; bag /erc/heading_visual_deg and /erc/visual_yaw to compare.
    heading_source:=gyro_gps   heading from gyro + GPS, no magnetometer (units whose
                               magnetometer does not see the rover turn: mission_botswana).
                               Declared by erc_localization's localization_global.launch.py;
                               reaches it from any mission launch. The first leg then starts
                               with checkpoint_controller_node driving ~5 m straight ahead
                               to anchor it (see heading_node.py).

Still by hand, exactly as with mission.launch.py -- and this is where the carrot
distance and the local obstacle map go, because both are
checkpoint_controller_node's parameters:

    ros2 run erc_controller checkpoint_controller_node --ros-args -p carrot_distance_m:=2.5
    # or, with the local map + replanning around what OSM does not have
    # (local_planner.py; needs perception:=true; never run in the field):
    ros2 run erc_controller checkpoint_controller_node --ros-args \
        -p carrot_distance_m:=1.5 -p local_replan:=true
    ros2 action send_goal /start_mission erc_controller_msgs/action/StartMission \\
        "{resume_from_latest_scanned: false}"

2.5 m, not the 1.5 m default: 1.5 was chosen to keep the MODEL's goal inside its
training distribution (median 1.6 m). Without the model that constraint is gone,
and in simulation 2.5 m halves the weave (3.0 -> 1.6 sign changes/min) at the
cost of p95 cross-track 0.98 -> 1.17 m from cutting corners. Do not use 2.5 m
with mission.launch.py: it would push the model's goal out of range.

With local_replan use 1.5 m: the carrot has to follow the local detours, and
2.5 m cuts their corners. controller_sim, 8 seeds x 8 scenarios with
obstacle_sidestep on: 1.5 m completed 63/64 with 0 collisions (2.5 m: 61/64).
"""

import os
import tempfile

import yaml


class _QuotedStrings(yaml.SafeDumper):
    pass


_QuotedStrings.add_representer(str, lambda d, v: d.represent_scalar('tag:yaml.org,2002:str', v, style='"'))

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription,
                            LogInfo, TimerAction)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

# Same reason as mission.launch.py: localization_global blocks on the first GPS
# fix, which only arrives once the bridge is up.
LOCALIZATION_DELAY_S = 5.0


def generate_launch_description():
    controller_yaml = os.path.join(
        get_package_share_directory('erc_controller'), 'config', 'controller.yaml')

    args = [
        DeclareLaunchArgument('perception', default_value='true',
                              description='run erc_perception free_space_node (shadow)'),
        DeclareLaunchArgument('obstacle_mode', default_value='height',
                              description="free_space_node: 'height' or 'contact' (segmentation + "
                                          "ground contact, against far-tree phantoms)"),
        DeclareLaunchArgument('depth_backend', default_value='da3',
                              description="free_space_node depth model: 'da3' or 'unidepth' "
                                          "(UniDepthV2; see mission_*_unidepth.launch.py)"),
        DeclareLaunchArgument('debug_images', default_value='true',
                              description='free_space_node: publish the overlay (ground green, obstacles '
                                          'red) and depth images for Foxglove'),
        DeclareLaunchArgument('drop_detection', default_value='false',
                              description='free_space_node (unidepth): report drop-offs / stairs '
                                          'going down; also stops at descents and hill tops'),
        # Outdoors the rover drives slopes (the organisers' tracks go to 18 deg): with the ground a
        # single plane fitted near the wheels, every ramp ahead read as a wall at its foot. 'slope'
        # lets the ground rise up to 20 deg/m; kerbs, steps and walls still stand out (20-oct,
        # erc_perception test/test_ground_slope.py). The plane is fitted on the lower quarter, as in
        # September: the lower 40 % is validated indoors only, and on the Costa Rica ramp frame it
        # brought a phantom from 1.97 to 1.58 m.
        DeclareLaunchArgument('ground_model', default_value='slope',
                              description="free_space_node (unidepth): 'slope' (outdoor) or 'plane'"),
        DeclareLaunchArgument('ground_fit_from', default_value='0.75',
                              description='free_space_node: fit the ground plane below this fraction of the image'),
        DeclareLaunchArgument('height_grid', default_value='false',
                              description="free_space_node (unidepth): the 2.5D grid -> /erc/height_cells, "
                                          "and /erc/free_space from it"),
        DeclareLaunchArgument('people', default_value='true',
                              description="YOLO26 'person' -> /erc/objects: checkpoint_controller_node "
                                          'waits for someone in the way and keeps them off its local map'),
        DeclareLaunchArgument('yolo_conf', default_value='0.5', description='YOLO26 minimum confidence'),
        DeclareLaunchArgument('obstacle_stop', default_value='false',
                              description='brake on /erc/free_space; never field-tested'),
        DeclareLaunchArgument('stop_distance_m', default_value='1.2',
                              description='must cover the 1.3 s loop delay; 0.8 m hit in simulation'),
        DeclareLaunchArgument('obstacle_sidestep', default_value='false',
                              description='side-step around obstacles (sidestep.py); never field-tested'),
        DeclareLaunchArgument('foxglove', default_value='false',
                              description='also start foxglove_bridge (127.0.0.1 only)'),
        DeclareLaunchArgument('foxglove_port', default_value='8766'),
        DeclareLaunchArgument('mission_markers', default_value='true',
                              description='publish the mission checkpoints for the Foxglove map (read-only)'),
        DeclareLaunchArgument('mission_url', default_value='http://localhost:8001/checkpoints-list',
                              description='/checkpoints-list for those markers'),
        DeclareLaunchArgument('visual_heading', default_value='false',
                              description='shadow heading from the camera yaw rate (/erc/heading_visual*)'),
        DeclareLaunchArgument('drive_mode', default_value='polar',
                              description="carrot_controller_node: 'polar' or 'reactive' (reactive_drive.py)"),
        DeclareLaunchArgument('pivot_exit_deg', default_value='20.0',
                              description='reactive: turn in place until the bearing is within this'),
        DeclareLaunchArgument('k_w_moving', default_value='0.45',
                              description='reactive: yaw gain while moving (Galileo plaza, 6-nov)'),
        DeclareLaunchArgument('blocked_switch_m', default_value='0.5',
                              description="reactive: room the other side needs to reverse a 'blocked' turn"),
    ]

    bridge = [
        Node(package='erc_bridge', executable='erc_data_node',
             name='erc_data_node', output='screen'),
        Node(package='erc_bridge', executable='erc_screenshot_node',
             name='erc_screenshot_node', output='screen'),
        Node(package='erc_bridge', executable='erc_control_node',
             name='erc_control_node', output='screen'),
        Node(package='erc_bridge', executable='erc_status_node',
             name='erc_status_node', output='screen'),
    ]

    static_map = [
        Node(package='erc_static_map', executable='erc_static_map_node',
             name='erc_static_map_node', output='screen'),
        Node(package='erc_static_map', executable='erc_astar_planner_node',
             name='erc_astar_planner_node', output='screen'),
    ]

    # A plain Node, no wrapper: there is no model, so no conda/venv to enter.
    # controller.yaml's /** block supplies the control parameters exactly as it
    # does for the model nodes; the node forces steering_source to carrot.
    controller = Node(
        package='erc_controller', executable='carrot_controller_node',
        name='carrot_controller_node', output='screen',
        parameters=[controller_yaml, {
            # bool/float through ParameterValue: a bare LaunchConfiguration is a
            # string, and the node declared these as bool/double
            'obstacle_stop': ParameterValue(LaunchConfiguration('obstacle_stop'), value_type=bool),
            'stop_distance_m': ParameterValue(LaunchConfiguration('stop_distance_m'), value_type=float),
            'obstacle_sidestep': ParameterValue(LaunchConfiguration('obstacle_sidestep'), value_type=bool),
            'drive_mode': LaunchConfiguration('drive_mode'),
            'reactive.pivot_exit_deg': ParameterValue(LaunchConfiguration('pivot_exit_deg'), value_type=float),
            'reactive.k_w_moving': ParameterValue(LaunchConfiguration('k_w_moving'), value_type=float),
            'reactive.blocked_switch_m': ParameterValue(LaunchConfiguration('blocked_switch_m'), value_type=float),
        }])

    perception = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory('erc_perception'), 'launch',
                         'free_space.launch.py')),
        launch_arguments={'obstacle_mode': LaunchConfiguration('obstacle_mode'),
                          'depth_backend': LaunchConfiguration('depth_backend'),
                          'drop_detection': LaunchConfiguration('drop_detection'),
                          'ground_model': LaunchConfiguration('ground_model'),
                          'ground_fit_from': LaunchConfiguration('ground_fit_from'),
                          'debug_images': LaunchConfiguration('debug_images'),
                          'height_grid': LaunchConfiguration('height_grid')}.items(),
        condition=IfCondition(LaunchConfiguration('perception')))

    # people only (no plants outdoors); ranged from free_space_node's distance image (unidepth), or
    # from the profile with da3
    people = ExecuteProcess(
        cmd=['ros2', 'run', 'erc_perception', 'yolo_wrapper', '--ros-args',
             '-p', ['conf:=', LaunchConfiguration('yolo_conf')], '-p', "classes:=['person']"],
        output='screen', condition=IfCondition(LaunchConfiguration('people')))

    foxglove = ExecuteProcess(
        cmd=['ros2', 'launch', 'foxglove_bridge', 'foxglove_bridge_launch.xml',
             ['port:=', LaunchConfiguration('foxglove_port')], 'address:=127.0.0.1',
             # every topic but the raw camera images (1.77 MB a frame: through an SSH tunnel Foxglove
             # ran ~20 s behind, 2026-10-09); their JPEGs are /erc/{front,rear}_camera/compressed
             "topic_whitelist:=['^(?!/erc/(front|rear)_camera$).*']"],
        output='log', condition=IfCondition(LaunchConfiguration('foxglove')))
    # the SDK's dashboard cannot show a local mission (its own list is empty, and :8001 does not
    # proxy its websocket): the checkpoints go to ROS for the Foxglove map
    markers = Node(package='erc_bridge', executable='mission_checkpoints_node',
                   name='mission_checkpoints_node', output='screen',
                   parameters=[{'checkpoints_url': LaunchConfiguration('mission_url')}],
                   condition=IfCondition(LaunchConfiguration('mission_markers')))
    # Shadow heading: the camera's yaw rate as a continuous gyro, into a second heading_node (gyro_gps) with the
    # operative one's configuration and every output renamed -- the mission keeps reading /erc/heading*.
    visual_yaw = Node(package='erc_perception', executable='visual_yaw_node', name='visual_yaw_node',
                      output='screen', condition=IfCondition(LaunchConfiguration('visual_heading')))
    heading_yaml = os.path.join(get_package_share_directory('erc_localization'), 'config', 'heading.yaml')
    with open(heading_yaml) as f:
        heading_params = dict(yaml.safe_load(f)['heading_node']['ros__parameters'])
    heading_params.update(source='gyro_gps', imu_topic='/erc/visual_imu',
                          heading_imu_topic='/erc/heading_visual', heading_deg_topic='/erc/heading_visual_deg',
                          debug_topic='/erc/heading_visual_debug', anchored_topic='/erc/heading_visual_anchored',
                          gyro_gps_debug_topic='/erc/heading_visual_gyro_gps')
    # through a file with every string quoted: dumped bare, imu_axis_map's "y" reads as a boolean to ROS (YAML 1.1)
    # and the node does not start ("Sequence should be of same type")
    heading_file = os.path.join(tempfile.gettempdir(), 'heading_node_visual.yaml')
    with open(heading_file, 'w') as f:
        yaml.dump({'heading_node_visual': {'ros__parameters': heading_params}}, f, Dumper=_QuotedStrings)
    heading_visual = Node(package='erc_localization', executable='heading_node.py', name='heading_node_visual',
                          output='screen', parameters=[heading_file],
                          condition=IfCondition(LaunchConfiguration('visual_heading')))
    localization = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory('erc_localization'), 'launch',
                         'localization_global.launch.py')))

    reminder = LogInfo(msg=(
        'mission_carrot up. Start by hand: ros2 run erc_controller '
        'checkpoint_controller_node --ros-args -p carrot_distance_m:=2.5  '
        '(with local map: -p carrot_distance_m:=1.5 -p local_replan:=true)'))

    return LaunchDescription(
        args + bridge + static_map + [
            controller,
            perception,
            people,
            foxglove,
            markers,
            visual_yaw,
            heading_visual,
            TimerAction(period=LOCALIZATION_DELAY_S, actions=[localization]),
            reminder,
        ])
