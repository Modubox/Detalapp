import struct
import math
import io
import streamlit as st

class AdvancedDentalBase:
    def __init__(self):
        self.vertices = []
        self.faces = []

    def read_stl_binary_from_bytes(self, data: bytes):
        f = io.BytesIO(data)
        f.read(80)
        num_triangles = struct.unpack("I", f.read(4))[0]

        self.vertices = []
        self.faces = []
        vertex_map = {}
        vertex_counter = 0

        for _ in range(num_triangles):
            f.read(12)

            tri = []
            for _ in range(3):
                v = struct.unpack("fff", f.read(12))
                key = (round(v[0],6), round(v[1],6), round(v[2],6))
                if key not in vertex_map:
                    vertex_map[key] = vertex_counter
                    self.vertices.append([v[0], v[1], v[2]])
                    vertex_counter += 1
                tri.append(vertex_map[key])

            self.faces.append(tri)
            f.read(2)

    def write_stl_binary_to_bytes(self):
        out = io.BytesIO()
        header = b"Dental Base WebApp"
        out.write(header + b" " * (80 - len(header)))
        out.write(struct.pack("I", len(self.faces)))

        for face in self.faces:
            v0 = self.vertices[face[0]]
            v1 = self.vertices[face[1]]
            v2 = self.vertices[face[2]]

            normal = self.calculate_normal(v0, v1, v2)

            out.write(struct.pack("fff", *normal))
            out.write(struct.pack("fff", *v0))
            out.write(struct.pack("fff", *v1))
            out.write(struct.pack("fff", *v2))
            out.write(struct.pack("H", 0))

        return out.getvalue()

    def calculate_normal(self, v0, v1, v2):
        e1 = [v1[i] - v0[i] for i in range(3)]
        e2 = [v2[i] - v0[i] for i in range(3)]
        normal = [
            e1[1]*e2[2] - e1[2]*e2[1],
            e1[2]*e2[0] - e1[0]*e2[2],
            e1[0]*e2[1] - e1[1]*e2[0]
        ]
        l = math.sqrt(sum(n*n for n in normal))
        if l > 0:
            normal = [n/l for n in normal]
        return normal

    def get_bounds(self):
        min_z = min(v[2] for v in self.vertices)
        max_z = max(v[2] for v in self.vertices)
        return min_z, max_z

    def compute_contour(self, z_ratio=0.7, band=1.0, margin=2.0):
        min_z, max_z = self.get_bounds()
        slice_z = min_z + (max_z - min_z) * z_ratio

        pts = [v for v in self.vertices if abs(v[2] - slice_z) <= band]
        pts2d = [[v[0], v[1]] for v in pts]

        cx = sum(p[0] for p in pts2d)/len(pts2d)
        cy = sum(p[1] for p in pts2d)/len(pts2d)

        pts2d.sort(key=lambda p: math.atan2(p[1]-cy, p[0]-cx))

        step = max(1, len(pts2d)//48)
        contour = pts2d[::step]

        expanded = []
        for x,y in contour:
            dx, dy = x-cx, y-cy
            l = math.sqrt(dx*dx+dy*dy)
            scale = (l+margin)/l if l>0 else 1
            expanded.append([cx+dx*scale, cy+dy*scale])

        return expanded, slice_z

    def generate_base(self, height=4.0, margin=2.0, z_ratio=0.7):
        contour, top_z = self.compute_contour(z_ratio=z_ratio, margin=margin)
        bottom_z = top_z - height

        start = len(self.vertices)

        for x,y in contour:
            self.vertices.append([x,y,bottom_z])
        for x,y in contour:
            self.vertices.append([x,y,top_z])

        cx = sum(p[0] for p in contour)/len(contour)
        cy = sum(p[1] for p in contour)/len(contour)

        center_bottom = len(self.vertices)
        self.vertices.append([cx,cy,bottom_z])
        center_top = len(self.vertices)
        self.vertices.append([cx,cy,top_z])

        n = len(contour)

        for i in range(n):
            v1 = start+i
            v2 = start+((i+1)%n)
            self.faces.append([center_bottom,v2,v1])

        for i in range(n):
            b1 = start+i
            b2 = start+((i+1)%n)
            t1 = start+n+i
            t2 = start+n+((i+1)%n)
            self.faces.append([b1,t1,t2])
            self.faces.append([b1,t2,b2])

        for i in range(n):
            v1 = start+n+i
            v2 = start+n+((i+1)%n)
            self.faces.append([center_top,v1,v2])


st.title("🦷 Dental Base Generator")

uploaded = st.file_uploader("STL hochladen", type=["stl"])

height = st.slider("Sockelhöhe", 2.0, 10.0, 4.0)
margin = st.slider("Rand", 0.0, 6.0, 2.0)
z_ratio = st.slider("Position (0 unten / 1 oben)", 0.4, 0.9, 0.7)

if uploaded:
    if st.button("Base generieren"):
        gen = AdvancedDentalBase()
        gen.read_stl_binary_from_bytes(uploaded.read())
        gen.generate_base(height=height, margin=margin, z_ratio=z_ratio)
        result = gen.write_stl_binary_to_bytes()

        st.download_button(
            "Download STL",
            result,
            file_name="dental_with_base.stl",
            mime="application/sla"
        )
