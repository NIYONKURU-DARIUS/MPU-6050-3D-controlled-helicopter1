import sys
import math
import serial
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from collections import deque
import numpy as np

# ----- CONFIG -----
PORT = 'COM10'  # <- change if needed
BAUD = 115200
WINDOW = 200

ser = serial.Serial(PORT, BAUD, timeout=1)

pitch_buf = deque(maxlen=WINDOW)
roll_buf  = deque(maxlen=WINDOW)
yaw_buf   = deque(maxlen=WINDOW)
x_idx     = deque(maxlen=WINDOW)

fig = plt.figure(figsize=(14, 6))

# Left: time-series
ax1 = fig.add_subplot(1, 2, 1)
(line_pitch,) = ax1.plot([], [], label="Pitch (°)", linewidth=2)
(line_roll,)  = ax1.plot([], [], label="Roll (°)", linewidth=2)
(line_yaw,)   = ax1.plot([], [], label="Yaw (°)", linewidth=2)
ax1.set_xlim(0, WINDOW)
ax1.set_ylim(-180, 180)
ax1.set_xlabel("Samples")
ax1.set_ylabel("Angle (°)")
ax1.set_title("MPU6050 Pitch, Roll & Yaw")
ax1.legend(loc="upper right")
ax1.grid(True, alpha=0.3)

# Right: 3D Plane model
ax2 = fig.add_subplot(1, 2, 2, projection='3d')
ax2.set_xlim([-3, 3])
ax2.set_ylim([-3, 3])
ax2.set_zlim([-3, 3])
ax2.set_xlabel('X')
ax2.set_ylabel('Y')
ax2.set_zlabel('Z')
ax2.set_title("3D Aircraft with Rotors")

# Scale factor for larger plane
SCALE = 1.5

# Define 3D airplane with proper width/thickness
def create_plane_geometry():
    vertices = []
    faces = []
    
    # Fuselage dimensions (scaled up)
    nose_x, tail_x = 1.8 * SCALE, -1.5 * SCALE
    fuse_width = 0.2 * SCALE
    fuse_height = 0.2 * SCALE
    
    # Nose (pointed)
    vertices.append([nose_x, 0, 0])  # 0: nose tip
    
    # Front fuselage cross-section (behind nose)
    front_x = 1.2 * SCALE
    vertices.extend([
        [front_x, fuse_width, fuse_height],   # 1: top-right
        [front_x, -fuse_width, fuse_height],  # 2: top-left
        [front_x, -fuse_width, -fuse_height], # 3: bottom-left
        [front_x, fuse_width, -fuse_height],  # 4: bottom-right
    ])
    
    # Rear fuselage cross-section
    rear_x = -0.9 * SCALE
    vertices.extend([
        [rear_x, fuse_width, fuse_height],    # 5: top-right
        [rear_x, -fuse_width, fuse_height],   # 6: top-left
        [rear_x, -fuse_width, -fuse_height],  # 7: bottom-left
        [rear_x, fuse_width, -fuse_height],   # 8: bottom-right
    ])
    
    # Tail section
    vertices.extend([
        [tail_x, 0, 0],  # 9: tail end
    ])
    
    # Wings (main) - larger
    wing_x = 0.3 * SCALE
    wing_span = 2.0 * SCALE
    wing_chord_front = 0.4 * SCALE
    wing_chord_back = 0.2 * SCALE
    wing_thick = 0.08 * SCALE
    
    vertices.extend([
        # Right wing
        [wing_x, wing_span, wing_thick],           # 10: right tip top front
        [wing_x - wing_chord_front, wing_span, wing_thick],     # 11: right tip top back
        [wing_x - wing_chord_front, wing_span, -wing_thick],    # 12: right tip bottom back
        [wing_x, wing_span, -wing_thick],          # 13: right tip bottom front
        
        [wing_x, fuse_width, wing_thick],          # 14: right root top front
        [wing_x - wing_chord_back, fuse_width, wing_thick],     # 15: right root top back
        [wing_x - wing_chord_back, fuse_width, -wing_thick],    # 16: right root bottom back
        [wing_x, fuse_width, -wing_thick],         # 17: right root bottom front
        
        # Left wing (mirror)
        [wing_x, -wing_span, wing_thick],          # 18: left tip top front
        [wing_x - wing_chord_front, -wing_span, wing_thick],    # 19: left tip top back
        [wing_x - wing_chord_front, -wing_span, -wing_thick],   # 20: left tip bottom back
        [wing_x, -wing_span, -wing_thick],         # 21: left tip bottom front
        
        [wing_x, -fuse_width, wing_thick],         # 22: left root top front
        [wing_x - wing_chord_back, -fuse_width, wing_thick],    # 23: left root top back
        [wing_x - wing_chord_back, -fuse_width, -wing_thick],   # 24: left root bottom back
        [wing_x, -fuse_width, -wing_thick],        # 25: left root bottom front
    ])
    
    # Tail fin (vertical stabilizer)
    tail_fin_height = 0.6 * SCALE
    vertices.extend([
        [tail_x + 0.15 * SCALE, 0, tail_fin_height],        # 26: tail fin top front
        [tail_x, 0, tail_fin_height],              # 27: tail fin top back
        [tail_x, 0, 0],                            # 28: tail fin bottom back
        [tail_x + 0.15 * SCALE, 0, 0],                      # 29: tail fin bottom front
    ])
    
    vertices = np.array(vertices)
    
    # Define faces
    faces.extend([
        [0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1],  # nose cone
    ])
    
    faces.extend([
        [1, 2, 6, 5], [2, 3, 7, 6], [3, 4, 8, 7], [4, 1, 5, 8],  # fuselage body
    ])
    
    faces.extend([
        [5, 6, 9], [6, 7, 9], [7, 8, 9], [8, 5, 9],  # tail cone
    ])
    
    # Right wing faces
    faces.extend([
        [10, 11, 12, 13],  [14, 15, 16, 17],
        [10, 14, 15, 11],  [13, 17, 16, 12],
        [10, 14, 17, 13],  [11, 15, 16, 12],
    ])
    
    # Left wing faces
    faces.extend([
        [18, 19, 20, 21],  [22, 23, 24, 25],
        [18, 22, 23, 19],  [21, 25, 24, 20],
        [18, 22, 25, 21],  [19, 23, 24, 20],
    ])
    
    # Tail fin
    faces.extend([
        [26, 27, 28, 29],  [29, 28, 27, 26],
    ])
    
    return vertices, faces

# Create helicopter rotors
def create_rotor(angle, position, rotor_radius=1.2 * SCALE, blade_width=0.15 * SCALE):
    """Create a rotor with 2 blades at given angle"""
    vertices = []
    faces = []
    
    # Center hub
    hub_radius = 0.1 * SCALE
    hub_height = 0.05 * SCALE
    center = np.array(position)
    
    # Blade 1
    blade1_angle = math.radians(angle)
    blade1_dir = np.array([math.cos(blade1_angle), math.sin(blade1_angle), 0])
    
    # Blade 2 (opposite)
    blade2_angle = math.radians(angle + 180)
    blade2_dir = np.array([math.cos(blade2_angle), math.sin(blade2_angle), 0])
    
    # Create blade 1 vertices
    blade1_tip = center + blade1_dir * rotor_radius
    blade1_root = center + blade1_dir * hub_radius
    perpendicular1 = np.array([-blade1_dir[1], blade1_dir[0], 0])
    
    v_start = len(vertices)
    vertices.extend([
        blade1_root + perpendicular1 * blade_width,
        blade1_root - perpendicular1 * blade_width,
        blade1_tip - perpendicular1 * blade_width * 0.3,
        blade1_tip + perpendicular1 * blade_width * 0.3,
    ])
    
    # Create blade 2 vertices
    blade2_tip = center + blade2_dir * rotor_radius
    blade2_root = center + blade2_dir * hub_radius
    perpendicular2 = np.array([-blade2_dir[1], blade2_dir[0], 0])
    
    vertices.extend([
        blade2_root + perpendicular2 * blade_width,
        blade2_root - perpendicular2 * blade_width,
        blade2_tip - perpendicular2 * blade_width * 0.3,
        blade2_tip + perpendicular2 * blade_width * 0.3,
    ])
    
    # Faces for blade 1 (top side)
    faces.append([v_start, v_start+1, v_start+2, v_start+3])
    # Faces for blade 2 (top side)
    faces.append([v_start+4, v_start+5, v_start+6, v_start+7])
    
    return np.array(vertices), faces

plane_vertices, plane_faces = create_plane_geometry()

# Create face colors
face_colors = []
for i, face in enumerate(plane_faces):
    if i < 4:
        face_colors.append('red')
    elif i < 12:
        face_colors.append('lightblue')
    elif i < 16:
        face_colors.append('red')
    elif i < 22:
        face_colors.append('blue')
    elif i < 28:
        face_colors.append('yellow')
    else:
        face_colors.append('orange')

plane_collection = Poly3DCollection([], alpha=0.9, linewidths=0.5, edgecolors='black')
ax2.add_collection3d(plane_collection)

# Rotor collection - single main rotor on top
rotor_main_collection = Poly3DCollection([], alpha=0.8, linewidths=1, edgecolors='darkgray')
rotor_mast_collection = Poly3DCollection([], alpha=0.95, linewidths=0.5, edgecolors='black')
ax2.add_collection3d(rotor_main_collection)
ax2.add_collection3d(rotor_mast_collection)

rotor_angle = 0  # Current rotor rotation angle

# Create rotor mast (connecting stick)
def create_rotor_mast(height=0.8 * SCALE, radius=0.04 * SCALE, segments=8):
    """Create a cylindrical mast connecting fuselage to rotor"""
    vertices = []
    faces = []
    
    # Bottom circle (on fuselage)
    bottom_center = np.array([0, 0, 0])
    # Top circle (at rotor)
    top_center = np.array([0, 0, height])
    
    # Create cylinder vertices
    for i in range(segments):
        angle = 2 * math.pi * i / segments
        x = radius * math.cos(angle)
        y = radius * math.sin(angle)
        
        # Bottom ring
        vertices.append([x, y, 0])
        # Top ring
        vertices.append([x, y, height])
    
    vertices = np.array(vertices)
    
    # Create side faces (rectangles)
    for i in range(segments):
        next_i = (i + 1) % segments
        bottom1 = i * 2
        top1 = i * 2 + 1
        bottom2 = next_i * 2
        top2 = next_i * 2 + 1
        
        faces.append([bottom1, bottom2, top2, top1])
    
    return vertices, faces

rotor_mast_vertices, rotor_mast_faces = create_rotor_mast()

def rotation_matrix(roll, pitch, yaw):
    r = math.radians(roll)
    p = math.radians(pitch)
    y = math.radians(yaw)

    Rx = np.array([[1, 0, 0],
                   [0, math.cos(r), -math.sin(r)],
                   [0, math.sin(r), math.cos(r)]])
    Ry = np.array([[math.cos(p), 0, math.sin(p)],
                   [0, 1, 0],
                   [-math.sin(p), 0, math.cos(p)]])
    Rz = np.array([[math.cos(y), -math.sin(y), 0],
                   [math.sin(y), math.cos(y), 0],
                   [0, 0, 1]])
    return Rz @ Ry @ Rx

def update_plane_3d(roll, pitch, yaw, rotor_ang):
    R = rotation_matrix(roll, pitch, yaw)
    rotated_vertices = plane_vertices @ R.T
    
    face_verts = [[rotated_vertices[idx] for idx in face] for face in plane_faces]
    plane_collection.set_verts(face_verts)
    plane_collection.set_facecolors(face_colors)
    
    # Rotor mast (connecting stick)
    rotated_mast = rotor_mast_vertices @ R.T
    mast_face_verts = [[rotated_mast[idx] for idx in face] for face in rotor_mast_faces]
    rotor_mast_collection.set_verts(mast_face_verts)
    rotor_mast_collection.set_facecolors(['silver'] * len(rotor_mast_faces))
    
    # Main rotor on top (center of aircraft, elevated)
    rotor_pos_main = np.array([0, 0, 0.8 * SCALE])  # Centered above fuselage
    rotor_verts_main, rotor_faces_main = create_rotor(rotor_ang, rotor_pos_main, rotor_radius=1.8*SCALE, blade_width=0.18*SCALE)
    rotated_rotor_main = rotor_verts_main @ R.T
    rotor_face_verts_main = [[rotated_rotor_main[idx] for idx in face] for face in rotor_faces_main]
    rotor_main_collection.set_verts(rotor_face_verts_main)
    rotor_main_collection.set_facecolors(['red', 'red'])

def parse_line(line):
    try:
        parts = line.strip().split(',')
        if len(parts) != 3:
            return None, None, None
        pitch = float(parts[0])
        roll = float(parts[1])
        yaw = float(parts[2])
        return pitch, roll, yaw
    except:
        return None, None, None

def init():
    line_pitch.set_data([], [])
    line_roll.set_data([], [])
    line_yaw.set_data([], [])
    update_plane_3d(0, 0, 0, 0)
    return (line_pitch, line_roll, line_yaw)

def update(frame):
    global rotor_angle
    rotor_angle += 20  # Rotate rotors
    
    for _ in range(5):
        raw = ser.readline().decode(errors='ignore')
        if not raw:
            break
        pitch, roll, yaw = parse_line(raw)
        if pitch is None:
            continue
        pitch_buf.append(pitch)
        roll_buf.append(roll)
        yaw_buf.append(yaw)
        x_idx.append(len(x_idx) + 1 if x_idx else 1)

    xs = list(range(len(x_idx)))
    line_pitch.set_data(xs, list(pitch_buf))
    line_roll.set_data(xs, list(roll_buf))
    line_yaw.set_data(xs, list(yaw_buf))
    ax1.set_xlim(max(0, len(xs) - WINDOW), max(WINDOW, len(xs)))

    if pitch_buf:
        update_plane_3d(roll_buf[-1], pitch_buf[-1], yaw_buf[-1], rotor_angle)
    
    # Rotate view slightly for dynamic effect
    ax2.view_init(elev=20, azim=frame * 0.3)

    return (line_pitch, line_roll, line_yaw)

ani = animation.FuncAnimation(fig, update, init_func=init, interval=30, blit=False)
plt.tight_layout()
plt.show()