"""Robot URDF and visual mesh preprocessing utilities for offline R2W2R twin scenes."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def _make_box_collision(name: str, xyz: str, size: str, rpy: str = "0 0 0") -> ET.Element:
    col = ET.Element("collision", {"name": name})
    ET.SubElement(col, "origin", {"xyz": xyz, "rpy": rpy})
    geom = ET.SubElement(col, "geometry")
    ET.SubElement(geom, "box", {"size": size})
    return col


def export_mesh_to_obj_mtl(mesh_path: Path, out_obj: Path) -> Path:
    """Convert a visual mesh (e.g. GLB/STL) to an Isaac-Sim-ready Z-up OBJ + PBR MTL pair."""
    import trimesh

    out_mtl = out_obj.with_suffix(".mtl")
    if out_obj.is_file() and out_mtl.is_file() and out_obj.stat().st_mtime >= mesh_path.stat().st_mtime:
        return out_obj

    out_obj.parent.mkdir(parents=True, exist_ok=True)
    loaded = trimesh.load(str(mesh_path))
    submeshes = list(loaded.dump()) if isinstance(loaded, trimesh.Scene) else [loaded]

    mtl_lines: list[str] = ["# PBR material export"]
    obj_lines: list[str] = [f"mtllib {out_mtl.name}"]
    v_offset = 0
    vn_offset = 0

    for si, mesh in enumerate(submeshes):
        if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
            continue
        mat_name = f"sub_{si}"
        mat = getattr(mesh.visual, "material", None)
        bc = getattr(mat, "baseColorFactor", None) if mat is not None else None
        if bc is not None and len(bc) >= 3:
            rgb = [float(bc[k]) / 255.0 if float(bc[k]) > 1.0 else float(bc[k]) for k in range(3)]
        else:
            rgb = [0.10, 0.10, 0.10]
        if max(rgb) > 0.65:
            rgb = [0.82, 0.82, 0.82]
            ns = 40.0
            ks = [0.22, 0.22, 0.22]
        else:
            rgb = [0.055, 0.055, 0.055]
            ns = 30.0
            ks = [0.15, 0.15, 0.15]

        mtl_lines.extend(
            [
                f"newmtl {mat_name}",
                f"Kd {rgb[0]:.4f} {rgb[1]:.4f} {rgb[2]:.4f}",
                f"Ks {ks[0]:.4f} {ks[1]:.4f} {ks[2]:.4f}",
                f"Ns {ns:.1f}",
                "d 1.0",
                "illum 2",
                "",
            ]
        )

        verts = np.asarray(mesh.vertices, dtype=np.float64)
        norms = np.asarray(mesh.vertex_normals, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int64)

        obj_lines.append(f"g {out_obj.stem}_{si}")
        obj_lines.append(f"usemtl {mat_name}")
        for vx, vy, vz in verts:
            obj_lines.append(f"v {vx:.6f} {vy:.6f} {vz:.6f}")
        for nx, ny, nz in norms:
            obj_lines.append(f"vn {nx:.5f} {ny:.5f} {nz:.5f}")
        for f0, f1, f2 in faces:
            a, b, c = f0 + 1 + v_offset, f1 + 1 + v_offset, f2 + 1 + v_offset
            na, nb, nc = f0 + 1 + vn_offset, f1 + 1 + vn_offset, f2 + 1 + vn_offset
            obj_lines.append(f"f {a}//{na} {b}//{nb} {c}//{nc}")
        v_offset += len(verts)
        vn_offset += len(norms)

    out_mtl.write_text("\n".join(mtl_lines) + "\n", encoding="utf-8")
    out_obj.write_text("\n".join(obj_lines) + "\n", encoding="utf-8")
    return out_obj


def _export_camera_mount_obj(out_obj: Path) -> Path:
    import trimesh

    out_mtl = out_obj.with_suffix(".mtl")
    if out_obj.is_file() and out_mtl.is_file():
        return out_obj
    out_obj.parent.mkdir(parents=True, exist_ok=True)
    box = trimesh.creation.box(extents=[0.024, 0.088, 0.024])
    box.apply_translation([-0.014, 0.0, 0.0])
    mtl_text = "newmtl cam_body\nKd 0.80 0.80 0.80\nKs 0.25 0.25 0.25\nNs 45.0\nd 1.0\nillum 2\n"
    out_mtl.write_text(mtl_text, encoding="utf-8")
    lines = [f"mtllib {out_mtl.name}", "g cam_body", "usemtl cam_body"]
    for vx, vy, vz in box.vertices:
        lines.append(f"v {vx:.6f} {vy:.6f} {vz:.6f}")
    for f0, f1, f2 in box.faces:
        lines.append(f"f {f0 + 1} {f1 + 1} {f2 + 1}")
    out_obj.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_obj


def build_runtime_robot_urdf(
    src_urdf: str | Path,
    mesh_root: str | Path,
    out_urdf: str | Path,
    *,
    package_prefix: str = "package://arx5_description/",
    sensor_prefix: str = "package://sensor_models/",
    gripper_joints: tuple[str, ...] = ("gripper_joint", "joint8"),
    gripper_upper_limit: float = 0.0445,
) -> Path:
    """Prepare a runtime robot URDF with resolved OBJ visual meshes, finger pad colliders, and aligned joint limits."""
    src_p = Path(src_urdf).expanduser().resolve()
    mesh_p = Path(mesh_root).expanduser().resolve()
    out_p = Path(out_urdf).expanduser().resolve()
    if not src_p.is_file():
        raise FileNotFoundError(f"Source robot URDF not found: {src_p}")

    out_p.parent.mkdir(parents=True, exist_ok=True)
    obj_dir = out_p.parent / "robot_obj"
    obj_dir.mkdir(parents=True, exist_ok=True)

    tree = ET.parse(src_p)
    root = tree.getroot()
    cam_obj: Path | None = None

    for link_el in root.findall("link"):
        lname = link_el.attrib.get("name", "")
        for vis in list(link_el.findall("visual")):
            mesh_el = vis.find("geometry/mesh")
            if mesh_el is None:
                continue
            fn = mesh_el.attrib.get("filename", "")
            if fn.startswith(package_prefix):
                rel = fn.removeprefix(package_prefix)
                abs_mesh = (mesh_p / rel).resolve()
                if not abs_mesh.is_file():
                    raise FileNotFoundError(f"Missing robot visual mesh: {abs_mesh}")
                stem = rel.replace("/", "_").rsplit(".", 1)[0]
                obj_path = export_mesh_to_obj_mtl(abs_mesh, obj_dir / f"{stem}.obj")
                mesh_el.attrib["filename"] = str(obj_path)
            elif fn.startswith(sensor_prefix):
                if cam_obj is None:
                    cam_obj = _export_camera_mount_obj(obj_dir / "wrist_camera_mount.obj")
                mesh_el.attrib["filename"] = str(cam_obj)

        for col in list(link_el.findall("collision")):
            link_el.remove(col)

        if lname == "link7":
            link_el.append(_make_box_collision("pad_link7_tip", "0.0444 -0.0219 -0.0010", "0.0488 0.0060 0.013"))
        elif lname == "link8":
            link_el.append(_make_box_collision("pad_link8_tip", "0.0444 0.0219 -0.0010", "0.0488 0.0060 0.013"))

    for joint_el in root.findall("joint"):
        for mimic in list(joint_el.findall("mimic")):
            joint_el.remove(mimic)
        lim = joint_el.find("limit")
        if lim is not None:
            jname = joint_el.attrib.get("name", "")
            if jname in gripper_joints:
                lim.attrib["lower"] = "0.0"
                lim.attrib["upper"] = f"{float(gripper_upper_limit):.4f}"
                lim.attrib["effort"] = "120"
                lim.attrib["velocity"] = "3.0"
            else:
                lim.attrib["lower"] = "-4.5"
                lim.attrib["upper"] = "4.5"
                lim.attrib["effort"] = "300"
                lim.attrib["velocity"] = "10.0"

    xml_bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    if out_p.is_file() and out_p.read_bytes() == xml_bytes:
        return out_p
    out_p.write_bytes(xml_bytes)
    return out_p


def urdf_fingerprint(urdf_path: str | Path) -> str:
    """Return a short SHA-256 fingerprint of a prepared URDF file."""
    return hashlib.sha256(Path(urdf_path).read_bytes()).hexdigest()[:16]


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Prepare a runtime robot URDF and OBJ/MTL visual meshes for R2W2R.")
    p.add_argument("--src-urdf", type=Path, required=True, help="Input robot URDF path")
    p.add_argument("--mesh-root", type=Path, required=True, help="Root directory containing visual meshes")
    p.add_argument("--out-urdf", type=Path, required=True, help="Output prepared URDF path")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    out = build_runtime_robot_urdf(args.src_urdf, args.mesh_root, args.out_urdf)
    print(f"[urdf_prep] Wrote runtime URDF: {out} (sha16={urdf_fingerprint(out)})")


if __name__ == "__main__":
    main()
