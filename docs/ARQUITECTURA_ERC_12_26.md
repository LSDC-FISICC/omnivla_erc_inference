# Arquitectura de navegación ERC (estado al 5-dic-2026)

Este documento describe la arquitectura tal como está en el código de los paquetes de despliegue
`Earth-rover-ros2-bridge` (erc_bridge, erc_localization, erc_static_map), `erc_perception` y `erc_controller`
(rama `master`). Cada afirmación remite al archivo de donde sale. Lo que no está en el código aparece
como **no encontrado**. Las tasas son las configuradas, salvo donde dice *medido*.

Rutas abreviadas:

- `bridge/` = `Earth-rover-ros2-bridge/`
- `perc/` = `erc_perception/`
- `ctrl/` = `erc_controller/erc_controller/`

---

## 1. Componentes compartidos

### 1.1 Grafo de nodos ROS 2 (común a ambas modalidades)

```mermaid
flowchart LR
  SDK[(FrodoBots SDK<br/>localhost:8000)]
  subgraph erc_bridge
    DATA[erc_data_node<br/>sondeo 10 Hz]
    SHOT[erc_screenshot_node<br/>sondeo 15 Hz]
    CTRL[erc_control_node]
    STAT[erc_status_node]
  end
  subgraph erc_localization [erc_localization: localization_local]
    MADG[imu_filter_madgwick<br/>attitude_filter]
    DELAY[erc_cmd_delay_node<br/>liberación 100 Hz]
    EKFL[ekf_local<br/>30 Hz, world=odom]
  end
  subgraph erc_perception
    FS[free_space_node<br/>rate_hz 3]
  end
  SDK -- /data --> DATA
  SDK -- /screenshot --> SHOT
  DATA -- /erc/imu --> MADG
  DATA -- "/erc/wheel_twist (vx)" --> EKFL
  DATA -- "/erc/imu (vyaw)" --> EKFL
  DATA -- /erc/data_latency --> DELAY
  DATA -- /erc/clock_offset --> X1(( ))
  SHOT -- /erc/clock_offset --> X1
  SHOT -- "/erc/front_camera (bgr8)" --> FS
  MADG -- /erc/imu_attitude --> CONS[nodos de misión]
  DELAY -- /cmd_vel/delayed --> EKFL
  EKFL -- "/erc/odometry/local<br/>TF odom→base_link" --> CONS
  FS -- "/erc/free_space (LaserScan, base_link)" --> CONS
  FS -- "/erc/height_cells (solo height_grid:=true)" --> CONS
  CONS -- /cmd_vel --> CTRL
  CONS -- /cmd_vel --> DELAY
  CTRL -- POST /control --> SDK
```

Tópicos y tasas:

| Tópico | Productor | Tasa configurada | Tasa medida en bags (6-nov, Galileo) |
|---|---|---|---|
| `/erc/imu`, `/erc/wheel_twist`, `/erc/gps`, `/erc/mags`, `/erc/orientation` | erc_data_node | sondeo 10 Hz (`poll_rate_hz`) | `/erc/imu` 9.4 Hz de media, en ráfagas de ~50 Hz; 85 % del tiempo en huecos > 0.2 s |
| `/erc/front_camera`, `/erc/rear_camera` (+ `/compressed`) | erc_screenshot_node | sondeo 15 Hz | no medido aquí |
| `/erc/data_latency`, `/erc/clock_offset` | erc_data_node (y `/erc/clock_offset` también erc_screenshot_node) | por respuesta del SDK | — |
| `/erc/image_latency`, `/erc/image_latency_rear` | erc_screenshot_node | por frame | — |
| `/erc/imu_attitude` | attitude_filter (madgwick) | por muestra de IMU | — |
| `/cmd_vel/delayed`, `/erc/cmd_delay` | erc_cmd_delay_node | timer 100 Hz | — |
| `/erc/odometry/local` | ekf_local | 30 Hz | ~30 Hz |
| `/erc/free_space` | free_space_node | `rate_hz` 3.0 (`perc/config/perception.yaml`) | ~2.1 Hz (bag 1300: 1820 msgs / 855 s) |
| `/erc/heading`, `/erc/heading_deg` | heading_node (solo outdoor) | `publish_rate_hz` 5.0 | ~5 Hz |
| `/cmd_vel` | nodo de misión | `control_rate_hz` 10 | ~10 Hz |

El SDK recibe una fijación GPS nueva a un ritmo propio. Esa tasa real: **no encontrado** (el nodo la republica a la
tasa de sondeo).

TFs estáticos (`bridge/erc_localization/launch/localization_local.launch.py`):

- `base_link→imu_link`: (0,0,0)
- `base_link→gps_link`: (0,0,0.10)
- `base_link→front_camera_optical_frame`: (0.12,0,0.15)
- `base_link→rear_camera_optical_frame`: (−0.12,0,0.15), con yaw π

### 1.2 Timing

**`/erc/clock_offset`** (`bridge/erc_bridge/erc_bridge/clock_sync.py`)

- `ClockSync` guarda pares (t_local_recepción, t_bot) en una ventana deslizante de 60 s, con un máximo de 2000 muestras.
- El offset es el mínimo de `t_local_recv − t_bot`. El mínimo corresponde a la respuesta que menos tardó, así que el
  offset estima el desfase de relojes más el retardo mínimo de red.
- t_bot es la marca más reciente que trae la respuesta, es decir el `timestamp` del servidor del SDK.
- Lo publican erc_data_node y erc_screenshot_node, cada uno con su propio `ClockSync`.

**Medición de latencia**

- `/erc/data_latency` = `t_recv − to_local(marca de bot más reciente)`.
- `/erc/image_latency` es el equivalente para los frames.
- Limitación conocida: esta latencia se mide contra el offset mínimo, así que subestima el retardo real.
  - `data_latency` dio una mediana de 0.26 s.
  - Las muestras de sensor llegaban 1.16 s después de su sello.
  - El retardo comando→giroscopio medido fue de ~1.3 s.
  - Los controladores usan el retardo medido aparte (1.3 s), no `/erc/data_latency`.

**`erc_cmd_delay_node`** (`bridge/erc_bridge/erc_bridge/erc_cmd_delay_node.py`)

- Republica `/cmd_vel` en `/cmd_vel/delayed`. El retardo es la mediana de las últimas 50 muestras de
  `/erc/data_latency` × `uplink_ratio` (1.0).
  - Valor por defecto 0.25 s, acotado a [0.05, 1.5] s.
  - Liberación a 100 Hz. El retardo aplicado se publica en `/erc/cmd_delay`.
- **No está en el camino del comando.** Sirve solo como entrada de control de `ekf_local` (`use_control: true`).
  El comando real va directo de `/cmd_vel` a erc_control_node.
- Lo lanza `localization_local.launch.py` (`run_cmd_delay`, por defecto true).

### 1.3 Heading

**Outdoor**

- Una sola fuente de rumbo absoluto: `heading_node.py` (`bridge/erc_localization/scripts/heading_node.py`).
  - Publica `/erc/heading` (Imu, solo yaw) a 5 Hz y `/erc/heading_deg`.
  - Publica también `/erc/heading_anchored` (latched).
  - Lo lanza `localization_global.launch.py`.
- Fuentes, parámetro `source` o argumento `heading_source:=`:

| Fuente | Qué usa |
|---|---|
| `magnetometer` | atan2 sobre `/erc/mags` calibrado (hard/soft iron de `heading.yaml`). Es el **default en `heading.yaml`** del repo. |
| `sdk_compass` | `/erc/orientation` del SDK (mismo sensor, sin corrección de hard iron; 33.7° rms contra 10.2° del magnetómetro corregido, según el docstring) |
| `gyro_gps` | `GyroGpsHeading`: el giroscopio se integra y se ajusta por Procrustes a ventanas de trayectoria GPS. Ventana de anclaje 6 m, con 4.5 m de recorrido GPS; corrección aplicada con `correction_slew_dps` 5. **Norte verdadero; no usa el magnetómetro.** Es la usada en los comandos de campo documentados (`docs/mapa_local_odometria.md`). |
| `fused` | gyro + GPS, y el magnetómetro solo si el último veredicto de `mag_calibrate.py` es VALID y reciente |

- Con `gyro_gps` o `fused` el rumbo va referido al norte verdadero:
  - `localization_global.launch.py` calcula la declinación WMM (pywmm, año 2026.0) en el primer fix;
  - pone la declinación de navsat a 0;
  - pasa la declinación a heading_node.
- **`/erc/mags`** se suscribe siempre (`_on_mag`).
  - Rechaza muestras cuya norma se aleja más de 50 % de la mediana móvil.
  - Rechaza saltos de más de 45°.
  - La lectura se usa para el rumbo publicado solo si la fuente primaria es `magnetometer`, o con `fused` y calibración
    VALID.
  - Con `gyro_gps` se usa una única vez, como rumbo *provisional* de arranque antes del primer anclaje GPS. Después se
    descarta.
  - Motivo del descarte (memoria de campo y docstrings): en varias unidades la calibración no fue válida. En Botswana
    el magnetómetro no veía la rotación, el rumbo quedó congelado y el robot giró en círculos. Además las unidades de
    la competencia cambian.
- Rumbo visual: `visual_yaw_node` + `heading_node_visual`, solo en sombra (`visual_heading:=true`), no gobierna nada.

**Indoor**

- `localization_local` no lanza heading_node.
- El rumbo es el yaw de `ekf_local`: giroscopio integrado y velocidad de rueda, sin magnetómetro, "unreliable next to
  steel and wiring" (`ctrl/erc_controller/indoor_mission_node.py`).

### 1.4 Percepción (`perc/erc_perception/free_space_node.py`)

- **Modelo de profundidad**, parámetro `depth_backend`:
  - `da3`: Depth Anything 3, `depth-anything/DA3-LARGE-1.1`, relativo. Es el default de `perception.yaml` y de
    `mission_carrot.launch.py`.
  - `unidepth`: **UniDepthV2 ViT-L, `lpiccinelli/unidepth-v2-vitl14`**, métrico. Es el default de
    `mission_indoor`/`mission_plants` y lo fija `mission_carrot_unidepth.launch.py`.
  - Cada backend corre en su venv (`.venv-depth` / `.venv-unidepth`), según `perc/launch/free_space.launch.py`.
- **Resolución:** el frame del SDK tal cual (1024×576 según `config/camera.yaml`), sin redimensionar en el nodo.
  `resolution_level` de UniDepthV2: **no encontrado** (se usa el del modelo).
- **Modelo de cámara** (`perc/erc_perception/geometry.py`, `config/camera.yaml`):
  - modelo de división (fisheye) con f 498.64, cx 497.51, cy 255.15, λ −0.33707, altura 0.145 m, pitch −0.2°;
  - UniDepthV2: el frame se *desdistorsiona* con `undistort_maps` a un pinhole con la misma f y el mismo centro, y se
    le pasa esa K;
  - DA3: se usan rayos (`camera_rays`) del modelo de división con el pitch y la altura nominales;
  - sin recorte.
- **Plano de suelo** (`ground_frame`):
  - se ajusta por frame sobre la parte baja de la imagen (`ground_fit_from`; launch outdoor 0.75, default del nodo
    0.6);
  - si sale inclinado más de 15° se vuelve al plano nominal;
  - la escala se fija para que la cámara quede a `camera_height_m` sobre el plano;
  - `ground_model` plane|slope (outdoor `slope`, pendiente máx. 20°).
- **Criterio de transitabilidad** (`obstacle_mode: height`):
  - un punto es obstáculo si su altura sobre el suelo está entre `clearance_m` 0.045 (despeje del MINI+) y
    `max_obstacle_height_m` 0.5 (más alto, con hueco debajo, son ramas);
  - nunca son obstáculo los rayos por encima de +2° de elevación, cielo y reflejos (`max_ray_elevation_deg`);
  - `contact` (SegFormer ADE20K) existe solo con DA3;
  - `drop_detection` (bordes/caídas) está apagado por defecto.
- **Perfil polar** (`profile_from_points` / `profile_from_depth`):
  - 25 sectores en ±60° (`fov_deg` 60, `n_bins` 25);
  - en cada sector, la distancia al obstáculo más cercano, con tope en `max_range_m` 3.0;
  - se publica como `LaserScan` `/erc/free_space` en `base_link`, sellado con la hora de captura del frame;
  - `shadow_mode: true` solo emite una advertencia: el perfil se publica igual y el nodo nunca escribe `/cmd_vel`.
- **Rejilla 2.5D** (`height_grid:=true`, solo con UniDepthV2):
  - `/erc/height_cells`: celdas de 0.10 m hasta 3.5 m;
  - el perfil se recalcula desde la rejilla (`height_grid.grid_profile`).
- **Dónde se consume:** ver 2.5 (outdoor) y 3.5 (indoor). En ambos casos alimenta **mapa local + control reactivo
  + reflejos** (envolvente de seguridad). No hay un nodo "supervisor" separado: **no encontrado**. Los reflejos viven
  dentro del nodo de misión.

---

## 2. OUTDOOR

Launch: `ctrl/launch/mission_carrot.launch.py` (o `mission_carrot_unidepth.launch.py`). Además, a mano,
`checkpoint_controller_node` + acción `/start_mission`.

### 2.1 Diagrama

```mermaid
flowchart LR
  SDK[(SDK :8000 / local_mission_server :8001)]
  subgraph loc [erc_localization: localization_global, tras TimerAction 5 s]
    NAV[navsat_transform<br/>10 Hz]
    GH[gps_heading_node]
    HN[heading_node<br/>5 Hz]
    EKFG[ekf_global<br/>30 Hz, world=map]
    EKFL[ekf_local<br/>30 Hz, world=odom]
  end
  subgraph sm [erc_static_map]
    SMN[erc_static_map_node<br/>srv generate_costmap]
    AST[erc_astar_planner_node<br/>srv plan_path]
  end
  FS[free_space_node]
  CK[checkpoint_controller_node<br/>a mano; único escritor de /cmd_vel]
  CR[carrot_controller_node<br/>polar o reactive]
  YOLO[yolo_wrapper personas]
  SDK -- checkpoints-list --> CK
  DATA[erc_data_node] -- /erc/gps --> NAV
  DATA -- /erc/gps --> GH
  DATA -- "/erc/imu, /erc/mags" --> HN
  GH -- /erc/gps_heading --> EKFG
  HN -- "/erc/heading" --> NAV
  HN -- "/erc/heading" --> EKFG
  EKFG -- /erc/odometry/global --> NAV
  NAV -- /odometry/gps --> EKFG
  NAV -- /erc/gps/filtered --> CK
  NAV -- /erc/gps/filtered --> CR
  HN -- /erc/heading_deg --> CK
  HN -- /erc/heading_deg --> CR
  EKFL -- /erc/odometry/local --> CK
  CK -- "GenerateCostmap(A,B)" --> SMN
  CK -- "PlanPath(costmap)" --> AST
  FS -- /erc/free_space --> CK
  FS -- /erc/free_space --> CR
  FS -- /erc/height_cells --> CK
  YOLO -- /erc/objects --> CK
  CK -- "/goal_gps (carrot) + /enable_inference" --> CR
  CR -- /erc/controller/cmd_vel --> CK
  CK -- /cmd_vel --> CTRL[erc_control_node]
  CK -- checkpoint-reached --> SDK
```

### 2.2 Localización

- **ekf_local** (`bridge/erc_localization/config/ekf_local.yaml`):
  - 30 Hz, `two_d_mode`, `world_frame: odom`;
  - fusiona `twist0` `/erc/wheel_twist` (solo vx) e `imu0` `/erc/imu` (solo vyaw);
  - entrada de control `/cmd_vel/delayed` (vx);
  - salida `/erc/odometry/local` y TF `odom→base_link`.
- **navsat_transform** (`localization_global.launch.py`):
  - entradas `/erc/gps`, `/erc/heading` y `/erc/odometry/global`;
  - 10 Hz, `delay` 3 s, `zero_altitude`, `use_odometry_yaw: false`;
  - salidas `/odometry/gps` (fix en el marco `map`) y `/erc/gps/filtered` (NavSatFix);
  - el launch bloquea hasta el primer fix de `/erc/gps`.
- **ekf_global** (`config/ekf_global.yaml`):
  - 30 Hz, `world_frame: map`, publica TF `map→odom` y `/erc/odometry/global`;
  - fusiona:
    - `odom0` `/odometry/gps`: x, y, con rechazo a 20;
    - `twist0` vx de rueda;
    - `imu0` vyaw de `/erc/imu`;
    - `imu1` yaw de `/erc/gps_heading` (rumbo sobre el suelo entre fixes consecutivos);
    - `imu2` yaw de `/erc/heading`;
  - `use_control: false`.
- **Lo que usan realmente los controladores:** `/erc/gps/filtered` + `/erc/heading_deg`. Con `local_map_pose:=odom`,
  además `/erc/odometry/local`.
  - El controlador no consume `/erc/odometry/global`: solo lo usa navsat_transform. Búsqueda en los nodos de
    `erc_controller` y `erc_bridge`: ninguna suscripción.
- **Marcos:**
  - TF `map→odom→base_link`;
  - el tramo usa además `leg_local` (este/norte en metros desde el inicio del tramo; padre `odom` con
    `leg_tf_parent`) y `leg_local→rover_leg`.

### 2.3 Planificación global

- **Construcción del costmap** (`bridge/erc_static_map/erc_static_map/erc_static_map_node.py`):
  - **Sin segmentación satelital ni anotación manual: no encontrado.**
  - El costmap se rasteriza de **OpenStreetMap** (osmnx/Overpass o API principal de OSM, con caché en disco y
    `prefetch_osm.py`), en UTM, con resolución 0.15 m/celda, por tramo (A = inicio, B = checkpoint).
  - Costos:

    | Elemento | Costo |
    |---|---|
    | Terreno sin mapear y vías peatonales | 0 |
    | residential/unclassified/service/living_street | 45 |
    | tertiary/secondary/primary | 90 |
    | **LETHAL 100**: building, highway=steps, barrier (wall, retaining_wall, city_wall, hedge), natural=cliff, landuse=flowerbed | 100 |

  - Las líneas se ensanchan antes de rasterizar: gradas 1.0 m, acantilado 0.5 m, resto 0.3 m. Sin inflación alrededor
    de lo letal.
  - Si la consulta de edificios falla, el costmap se marca incompleto.
- **Planificador** (`erc_astar_planner_node.py`):
  - A* sobre rejilla de 8 vecinos, heurística octil;
  - las celdas ≥ 100 bloquean y el resto escala el costo del paso;
  - no corta esquinas entre celdas letales;
  - devuelve el camino celda a celda en ENU local respecto de A.
- **Waypoints** (`ctrl/erc_controller/checkpoint_controller_node.py`):
  - los checkpoints salen de `checkpoint_list_url`: SDK `:8000/checkpoints-list`, o `local_mission_server :8001`;
  - por tramo: `GenerateCostmap` y luego `PlanPath`;
  - el camino se reduce por línea de vista contra el mismo costmap, de modo que ningún segmento cruza celdas letales;
  - si los servicios no están: interpolación GPS en línea recta, `max_waypoint_spacing_m` 15;
  - la ruta no se sigue por waypoints sino con un **carrot**: un punto a `carrot_distance_m` (1.5) por delante de la
    proyección del robot sobre la ruta, re-publicado a `carrot_rate_hz` 3;
  - llegada: dentro de `checkpoint_proximity_m` (default 8; comando de campo documentado 4.0), confirmada contra
    `checkpoint-reached`.

### 2.4 Planificador local y controlador

- **Replanificador local** (`local_replan`, default false; en el comando de campo documentado: true).
  - Implementación: `local_planner.LocalReplanner`, dentro de checkpoint_controller_node.
  - Mapa log-odds en `leg_local`:
    - resolución 0.2 m;
    - `inflate_m` 0.45, `soft_m` 1.2;
    - `map_fov_deg` 40;
    - `check_ahead_m` 5.
  - Se alimenta del perfil (`map_source:=profile`) o de la rejilla 2.5D (`cells`).
  - Si la ruta adelante queda bloqueada, inserta un A* hasta el primer punto libre de la ruta.
  - Con `local.goal_mode:=true` replanifica cada `goal_replan_s` 1.0 hacia la meta.
  - Pose del mapa: `local_map_pose` `gps` (default) u `odom` (comando de campo: `odom`; el GPS solo mueve el
    checkpoint con τ 20 s).
  - Recuperaciones opcionales (`local_recovery.py`):
    - `recovery.explore` (frontera);
    - `recovery.turnback_look`;
    - `backoff`.
- **Controlador** (`carrot_controller_node.py`), lanzado por `mission_carrot.launch.py`:
  - **Meta:** `/goal_gps` (NavSatFix del carrot). El nodo la convierte a marco robot con `/erc/gps/filtered` +
    `/erc/heading_deg`, es decir, rumbo y distancia al carrot en `base_link`.
  - `drive_mode:=polar` (default del launch; parámetros en `ctrl/config/controller.yaml`):
    - ley polar de crucero: `max_linear_vel` 0.3, `min_linear_vel` 0.25, `max_angular_vel` 0.3;
    - `k_heading` 0.5, banda muerta 6°;
    - compensación de retardo 1.3 s;
    - frenado entre 30° y 60°;
    - giro en sitio (`goal_turn`) por encima de 90° y hasta bajar de 45°, a 0.3 rad/s.
  - `drive_mode:=reactive` (`reactive_drive.py`; el usado en los comandos de campo documentados). Cada tick:
    - elige un rumbo entre candidatos a ±45° cada 2.5°;
    - costo: holgura del perfil (`w_clear` 1.5) + desvío respecto al carrot (`w_goal` 1.0) + cambio (`w_prev` 0.4);
    - `v` entre 0.10 y 0.25 según la holgura (`d_stop` 0.7, `d_full` 1.8 m);
    - `w = k_heading·err` (0.7), saturado a `w_max` 0.35;
    - predicción con retardo 1.3 s y `k_w_moving`;
    - giro en sitio desde 70° a 0.30 rad/s.
    - Valores que pasa el launch: `pivot_exit_deg` 20 (termina el giro hasta 20°), `k_w_moving` 0.45,
      `blocked_switch_m` 0.5.
    - Sin perfil fresco (`profile_max_age_s` 1.0), se detiene.
  - Publica `/erc/controller/cmd_vel`.
  - checkpoint_controller_node lo filtra antes de `/cmd_vel`:
    - límites de aceleración: lineal 0.3/0.6, angular 0.6/1.2;
    - reflejos de personas (esperar), retroceso (`backoff`) e inclinación (parar a 25°, retroceder a 0.25 m/s, reanudar
      bajo 20°).
- `obstacle_stop` y `obstacle_sidestep` (`sidestep.py`): implementados, apagados por defecto, ignorados con `reactive`.

### 2.5 Uso de la percepción (outdoor)

- `/erc/free_space` alimenta:
  1. a `carrot_controller_node`, para elegir el rumbo y la velocidad (modo reactive), o para el frenado o sidestep
     opcionales (modo polar);
  2. al mapa local de `checkpoint_controller_node` (`map_source:=profile`), que es la base del replanificador.
- `/erc/height_cells` sustituye al perfil en el mapa local con `map_source:=cells` y `height_grid:=true`.
- Personas: `yolo_wrapper` → `/erc/objects`. Se quitan del mapa (`people_mask`) y, si están en el camino, el robot
  espera (`people_wait`).

---

## 3. INDOOR

Hay dos misiones indoor, ambas sin GPS:

- **Macetas** (exploración sin mapa, la que se usó en campo en octubre): `ctrl/launch/mission_plants.launch.py` +
  `plants_controller.launch.py` + acción `/start_mission`.
- **NYU por imágenes** (conos en un circuito conocido): `ctrl/launch/mission_indoor.launch.py` (`mission:=images`) +
  `image_checkpoint_controller_node` a mano. La variante antigua `mission:=track` usa `indoor_mission_node`.

### 3.1 Diagrama (misión de macetas)

```mermaid
flowchart LR
  DATA[erc_data_node] -- "/erc/wheel_twist, /erc/imu" --> EKFL[ekf_local<br/>30 Hz, world=odom]
  SHOT[erc_screenshot_node] -- /erc/front_camera --> FS[free_space_node<br/>UniDepthV2]
  SHOT -- /erc/front_camera --> OD[object_detector_node<br/>YOLO26 'potted plant']
  EKFL -- /erc/odometry/local --> M[image_checkpoint_controller_node<br/>explore:=true, ExploreSearchMission<br/>único escritor de /cmd_vel]
  FS -- /erc/free_space --> M
  FS -- /erc/free_space --> LM[local_map_node<br/>solo visualización]
  OD -- /erc/objects --> M
  MADG[attitude_filter] -- /erc/imu_attitude --> M
  M -- "/erc/explore/map, /erc/explore/objects" --> VIZ[Foxglove]
  M -- "drive:=route → /goal_gps en /erc/indoor/fix" --> CR[carrot_controller_node o MPPI]
  CR -- /erc/controller/cmd_vel --> M
  M -- /cmd_vel --> CTRL[erc_control_node]
```

En la misión NYU, `cone_detector_node` → `/erc/cones` reemplaza a YOLO26. Por defecto conduce el carrot
(`drive` no aplica) leyendo el pseudo-fix `/erc/indoor/fix` + `/erc/indoor/heading_deg`.

### 3.2 Localización sin GPS

- Solo `localization_local`: ekf_local con rueda + giroscopio, salida `/erc/odometry/local` y TF `odom→base_link`.
  - Es el mismo EKF que outdoor, sin `ekf_global`, navsat ni heading_node.
  - `localization_global` no se lanza porque bloquea esperando el primer fix.
- En `/start_mission`, la misión ancla la odometría:
  - macetas: la pose al enviar la meta es el origen del mapa (0,0, mirando +x);
  - NYU: la pose de inicio del archivo de pista `config/indoor_nyu_track.yaml`.
- NYU, además: `loop_patrol.WallLocalizer` corrige la pose ajustando punto contra pared el perfil `/erc/free_space` con
  las paredes conocidas (`localize`, default true).
- La pose corregida sale como **pseudo-fix** NavSatFix en `/erc/indoor/fix` + `/erc/indoor/heading_deg`, para que
  carrot_controller_node funcione sin cambios (`gps_topic`/`compass_topic` remapeados en `mission_indoor.launch.py`).
- `odom_rescale.OdomRescaler` (escala del giroscopio medida con la cámara) existe como módulo, pero **ningún nodo lo
  instancia** (búsqueda en el paquete: no encontrado en nodos).
- AprilTags, mapa de ocupación + AMCL y filtros H∞ (`bridge/erc_hinf_*`, repo RA-L aparte) no están en ningún launch de
  misión indoor: **no encontrado** en la ruta de misión.

### 3.3 Definición de la meta

- **Macetas:** no hay coordenadas.
  - La meta es contar `plants` (default 3) objetos de clase `potted plant` (`config/indoor_plants_goals.yaml`).
  - Cada uno cuenta al pasar a menos de `count_m` (2.0 m). Dos detecciones a menos de `apart_m` (1.5 m) son la misma
    maceta.
  - Límite de tiempo `timeout_s` 1800.
  - Mientras tanto, el destino local es la dirección abierta que lleva a terreno no visto; si no hay, una frontera del
    mapa por A*.
- **NYU:** una lista de imágenes de conos (`config/indoor_nyu_goals.yaml`).
  - El color de cada cono se lee de la imagen; el nodo no arranca si una imagen es ambigua.
  - Los conos detectados se mapean y se visitan en el orden de las imágenes, por el lado más corto del circuito.
  - La llegada se confirma con `/checkpoint-reached` (`confirm_with_sdk`).

### 3.4 Planificador local y controlador

- **Macetas, `drive:=reactive`** (default de `plants_controller.launch.py`):
  - la misma clase `ReactiveDrive`, con los defaults de `reactive_drive.py`: `pivot_exit_deg` 70 y
    `blocked_switch_m` 0 (los cambios del 11-nov no tocan indoor);
  - la llama `ExploreSearchMission` desde dentro de la misión, a `tick_rate_hz` 5;
  - la meta del reactivo es el rumbo al destino de exploración (en `odom` anclado);
  - el carrot/MPPI lanzado no se escucha.
- **Macetas, `drive:=route`:** la ruta va al carrot (`turn_enter_deg` 30) o a Nav2 MPPI (`controller:=mppi`;
  `controller_server` + `nav2_route_follower_node` con la dinámica de `config/rover_dynamics.yaml`).
- **Mapa:** el de `explore_search` (desde `/erc/free_space`):
  - local: radio 5 m, olvida lo visto hace más de 10 m recorridos;
  - fronteras + A*;
  - con `turn:=right` gira a la derecha en esquinas hasta que se abre un pasillo nuevo.
- **Envolvente de seguridad** (`safety_envelope.py`, parámetros del launch):
  - 0.15 m/s con algo a menos de 1.0 m;
  - parar a 0.6 m en ±20°;
  - retroceder recto con algo a menos de 0.35 m en ±40°;
  - parar si el perfil o la actitud están viejos;
  - parar por inclinación.
- **NYU:**
  - `LoopPatrolMission` con carrot de 1.5 m;
  - carrot_controller_node a 0.25 m/s, giro en sitio desde 45° (`turn_enter_deg`);
  - replanificación local con las paredes conocidas como capa estática;
  - la envolvente filtra todo comando.
- **Diferencias con OUTDOOR:**
  - sin costmap OSM;
  - meta en `odom` anclado en vez de GPS;
  - velocidad 0.25 contra 0.3;
  - el reactivo usa los defaults sin los ajustes de Galileo;
  - la envolvente de seguridad bloquea por obstáculo (outdoor solo tiene la capa de inclinación activa,
    `_safety_params`);
  - la misión, no el carrot, conduce por defecto (macetas).

### 3.5 Uso de la percepción (indoor)

- `/erc/free_space` alimenta:
  1. el mapa de exploración o replanificación;
  2. el reactivo (rumbo y velocidad);
  3. la envolvente de seguridad (lento, parar, retroceder);
  4. en NYU, la localización contra paredes.
- YOLO26 (`/erc/objects`) cuenta macetas y enmascara personas. En NYU, `/erc/cones`.
- `local_map_node` (`/erc/local_map`) solo visualiza; no comanda.

---

## 4. Cambio entre modalidades

- **Manual, por launch file.**
  - Outdoor: `mission_carrot[_unidepth].launch.py` + `checkpoint_controller_node`.
  - Indoor: `mission_plants.launch.py` + `plants_controller.launch.py`, o `mission_indoor.launch.py` +
    `image_checkpoint_controller_node`.
- **Cambio automático** (criterio por calidad de GPS, umbral u otro): **no encontrado**.
- **Parámetro o tópico que conmute** en caliente entre modalidades: **no encontrado**.
- **Qué se reinicia:** al ser procesos distintos, todo arranca de cero.
  - Outdoor: ekf_global/navsat anclan el marco `map` en el primer fix. heading_node arranca sin anclaje (`gyro_gps`:
    rumbo provisional hasta 6 m de GPS, con `anchor_drive` en checkpoint_controller_node). `leg_local` se fija al
    inicio de cada tramo, o al del primero con `local_map_pose:=odom`. El mapa local se conserva entre tramos con
    `local.keep_map`.
  - Indoor: el ancla de la misión se toma en `/start_mission`. El mapa de exploración empieza vacío. El estado se
    guarda en `state_file` cada 2 s para reanudar.
  - Procedimiento documentado para reiniciar o transferir costmaps y anclas al cambiar de modalidad dentro de una misma
    ejecución: **no encontrado**.

---

## 5. Comparación

| | OUTDOOR | INDOOR (macetas / NYU) |
|---|---|---|
| Localización | ekf_local (odom) + navsat + ekf_global (map) + heading_node (`gyro_gps` en campo); el control usa `/erc/gps/filtered` + `/erc/heading_deg`, el mapa local `odom` opcional | solo ekf_local (rueda + gyro), anclado en `/start_mission`; NYU: + corrección contra paredes; pseudo-fix `/erc/indoor/fix` |
| Fuente de la meta | checkpoints GPS del SDK / local_mission_server | macetas: contar N `potted plant`; NYU: imágenes de conos |
| Planificador global | costmap OSM por tramo + A* 8-vecinos + reducción por línea de vista | macetas: ninguno (fronteras + A* en mapa local); NYU: circuito conocido (`indoor_nyu_track.yaml`) |
| Planificador local | `LocalReplanner` (log-odds, A*, goal_mode) en checkpoint_controller_node, con `local_replan:=true` | mapa local de `explore_search` (radio 5 m) / replanner de `loop_patrol` con paredes conocidas |
| Controlador | carrot_controller_node: polar (default del launch) o reactive (campo) con `pivot_exit_deg` 20, `k_w_moving` 0.45, `blocked_switch_m` 0.5 | macetas: `ReactiveDrive` dentro de la misión (defaults); `drive:=route` → carrot (0.25 m/s, giro desde 30°) o MPPI; NYU: carrot 0.25 m/s, giro desde 45° |
| Uso de percepción | perfil → reactivo + mapa local; height_cells opcional; personas | perfil → reactivo + mapa + envolvente + (NYU) paredes; YOLO26 / conos |
| Launch | `mission_carrot.launch.py` / `mission_carrot_unidepth.launch.py` + `checkpoint_controller_node` | `mission_plants.launch.py` + `plants_controller.launch.py`; `mission_indoor.launch.py` + `image_checkpoint_controller_node` |

---

## 6. Estado por componente

Fuentes de evidencia de prueba: los docstrings del código y `docs/`, y las notas de campo del equipo con fecha. Una
entrada "probado en campo" no garantiza la versión actual del código: donde hubo cambios posteriores, se indica.

| Componente | Estado | Evidencia |
|---|---|---|
| erc_bridge (data, screenshot, control, status) | implementado y probado | en todas las corridas de campo |
| ClockSync / `/erc/data_latency` | implementado y probado; subestima el retardo real | 0.26 s medido contra ~1.3 s comando→gyro |
| erc_cmd_delay_node (entrada de control de ekf_local) | implementado y en uso | `localization_local.launch.py` |
| ekf_local | implementado y probado | outdoor e indoor |
| navsat + ekf_global | implementado y probado | outdoor; `/erc/odometry/global` sin consumidor en el control |
| heading_node `gyro_gps` | implementado y probado en campo | comandos de campo de 30-oct y 6-nov |
| heading_node `correction_slew_dps` 5 (11-nov) | implementado, **sin probar en campo** | simulado (repetición de bags: saltos > 10° de 2–13 a 0) |
| heading_node `fused` | implementado; uso en campo **no encontrado** en los comandos documentados | — |
| heading_node `magnetometer` (default de heading.yaml) | implementado; en campo no válido en varias unidades | veredictos NOT VALID de `mag_calibrate.py` |
| visual_yaw / heading_node_visual | experimental (sombra) | `visual_heading:=true` |
| free_space_node DA3 | implementado y probado | falsos positivos de cielo y árboles lejanos (53 %) |
| free_space_node UniDepthV2 | implementado y probado | outdoor 30-oct/6-nov; indoor oct |
| height_grid 2.5D / `map_source:=cells` | implementado, probado en campo con resultados parciales | 3-nov: 1ª corrida atascada por deriva de rumbo |
| drop_detection | implementado, opcional, apagado por defecto | — |
| obstacle_mode `contact` | experimental | solo DA3 |
| OSM costmap + A* | implementado y probado | caché en disco tras fallas de Overpass |
| Segmentación satelital | **no encontrado** | — |
| Carrot + reducción por línea de vista | implementado y probado | — |
| `LocalReplanner` (local_replan, goal_mode, odom pose) | implementado y probado en campo | 30-oct (T5) |
| recovery.explore / turnback_look / backoff | implementado; probado en simulación; uso en campo en el comando T5 | — |
| carrot polar | implementado y probado | campo sept–oct |
| reactive outdoor | implementado y probado en campo | bags del 6-nov (el docstring de carrot_controller_node todavía dice "never run outdoors": desactualizado) |
| reactive `pivot_exit_deg` / `blocked_switch_m` / `k_w_moving` 0.45 (11-nov) | implementado, **sin probar en campo** | simulado: pivote-avance-pivote 1.4 → 0.1/min, 38/40 = 38/40 |
| obstacle_stop | implementado, sin probar en campo | apagado por defecto |
| obstacle_sidestep | implementado, probado en campo (22-sept) | apagado por defecto |
| Personas (people_mask / people_wait) | implementado y probado en campo indoor | 16-oct; en outdoor, prueba **no encontrado** |
| Misión de macetas reactive (explore_search) | implementado y probado en campo | 15-16 oct (14 macetas, 58 % en movimiento) |
| Misión de macetas `drive:=route` + MPPI | implementado; en campo oscilaba | 14-oct |
| Misión NYU por imágenes (loop_patrol, WallLocalizer) | implementado, **sin probar en el rover** | docstring: "nothing tested on the rover beforehand"; solo simulación |
| `odom_rescale` | experimental: módulo sin nodo que lo use | — |
| Cambio automático de modalidad | **no encontrado** | — |
