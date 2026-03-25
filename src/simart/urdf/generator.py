"""URDF file generation for articulated assets.

Generates URDF XML files from part segmentation results and
kinematic parameters (joint types, axes, limits, materials).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


@dataclass
class MaterialProperties:
    """Physical material properties for a link."""

    name: str = "Default"
    density: float = 1000.0  # kg/m^3
    friction: float = 0.5
    color: tuple[float, float, float, float] = (0.7, 0.7, 0.7, 1.0)  # RGBA


@dataclass
class JointConfig:
    """Configuration for a URDF joint."""

    name: str = ""
    joint_type: Literal["fixed", "revolute", "prismatic"] = "fixed"
    parent_link: str = ""
    child_link: str = ""
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    lower_limit: float = 0.0
    upper_limit: float = 0.0
    effort: float = 100.0
    velocity: float = 1.0


@dataclass
class LinkConfig:
    """Configuration for a URDF link."""

    name: str = ""
    mesh_path: str | None = None
    mass: float = 1.0
    material: MaterialProperties = field(default_factory=MaterialProperties)
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass
class ArticulatedAsset:
    """Complete specification of an articulated asset."""

    name: str = "object"
    global_scale: float = 1.0
    links: list[LinkConfig] = field(default_factory=list)
    joints: list[JointConfig] = field(default_factory=list)


class URDFGenerator:
    """Generate URDF files from articulated asset specifications.

    Usage:
        asset = ArticulatedAsset(
            name="cabinet",
            links=[...],
            joints=[...],
        )
        generator = URDFGenerator()
        urdf_str = generator.generate(asset)
        generator.save(asset, "cabinet.urdf")
    """

    def generate(self, asset: ArticulatedAsset) -> str:
        """Generate URDF XML string from an ArticulatedAsset.

        Args:
            asset: The articulated asset specification.

        Returns:
            URDF XML string.
        """
        robot = ET.Element("robot", name=asset.name)

        for link in asset.links:
            self._add_link(robot, link, asset.global_scale)

        for joint in asset.joints:
            self._add_joint(robot, joint)

        # Pretty-print XML
        ET.indent(robot, space="  ")
        return ET.tostring(robot, encoding="unicode", xml_declaration=True)

    def save(self, asset: ArticulatedAsset, path: str | Path) -> None:
        """Generate and save URDF to file.

        Args:
            asset: The articulated asset specification.
            path: Output file path.
        """
        urdf_str = self.generate(asset)
        Path(path).write_text(urdf_str, encoding="utf-8")

    def _add_link(
        self, robot: ET.Element, link: LinkConfig, global_scale: float
    ) -> None:
        """Add a link element to the URDF."""
        link_elem = ET.SubElement(robot, "link", name=link.name)

        # Visual
        visual = ET.SubElement(link_elem, "visual")
        vis_origin = ET.SubElement(visual, "origin")
        vis_origin.set("xyz", f"{link.origin[0]} {link.origin[1]} {link.origin[2]}")
        vis_origin.set("rpy", "0 0 0")

        geometry = ET.SubElement(visual, "geometry")
        if link.mesh_path:
            mesh_elem = ET.SubElement(geometry, "mesh", filename=link.mesh_path)
            s = global_scale
            mesh_elem.set("scale", f"{link.scale[0]*s} {link.scale[1]*s} {link.scale[2]*s}")
        else:
            ET.SubElement(geometry, "box", size="0.1 0.1 0.1")

        # Material
        material = ET.SubElement(visual, "material", name=link.material.name)
        color = ET.SubElement(material, "color")
        r, g, b, a = link.material.color
        color.set("rgba", f"{r} {g} {b} {a}")

        # Collision (same as visual)
        collision = ET.SubElement(link_elem, "collision")
        col_origin = ET.SubElement(collision, "origin")
        col_origin.set("xyz", f"{link.origin[0]} {link.origin[1]} {link.origin[2]}")
        col_origin.set("rpy", "0 0 0")

        col_geometry = ET.SubElement(collision, "geometry")
        if link.mesh_path:
            col_mesh = ET.SubElement(col_geometry, "mesh", filename=link.mesh_path)
            s = global_scale
            col_mesh.set("scale", f"{link.scale[0]*s} {link.scale[1]*s} {link.scale[2]*s}")
        else:
            ET.SubElement(col_geometry, "box", size="0.1 0.1 0.1")

        # Inertial
        inertial = ET.SubElement(link_elem, "inertial")
        ET.SubElement(inertial, "mass", value=str(link.mass))
        inertia = ET.SubElement(inertial, "inertia")
        # Simple box inertia approximation
        m = link.mass
        ixx = m * 0.01
        inertia.set("ixx", str(ixx))
        inertia.set("ixy", "0")
        inertia.set("ixz", "0")
        inertia.set("iyy", str(ixx))
        inertia.set("iyz", "0")
        inertia.set("izz", str(ixx))

    def _add_joint(self, robot: ET.Element, joint: JointConfig) -> None:
        """Add a joint element to the URDF."""
        joint_elem = ET.SubElement(
            robot, "joint", name=joint.name, type=joint.joint_type
        )

        # Parent and child
        ET.SubElement(joint_elem, "parent", link=joint.parent_link)
        ET.SubElement(joint_elem, "child", link=joint.child_link)

        # Origin
        origin = ET.SubElement(joint_elem, "origin")
        origin.set(
            "xyz",
            f"{joint.origin[0]} {joint.origin[1]} {joint.origin[2]}",
        )
        origin.set("rpy", "0 0 0")

        # Axis (not needed for fixed joints)
        if joint.joint_type != "fixed":
            axis = ET.SubElement(joint_elem, "axis")
            axis.set(
                "xyz",
                f"{joint.axis[0]} {joint.axis[1]} {joint.axis[2]}",
            )

            # Limits
            limit = ET.SubElement(joint_elem, "limit")
            limit.set("lower", str(joint.lower_limit))
            limit.set("upper", str(joint.upper_limit))
            limit.set("effort", str(joint.effort))
            limit.set("velocity", str(joint.velocity))


def build_asset_from_parts(
    name: str,
    parts: dict[int, dict],
    global_scale: float = 1.0,
) -> ArticulatedAsset:
    """Build an ArticulatedAsset from a dictionary of part specifications.

    Args:
        name: Object name.
        parts: Dict mapping part_id -> part spec dict with keys:
            - 'name': str (link name)
            - 'mesh_path': str (path to part mesh file)
            - 'joint_type': str ('fixed', 'revolute', 'prismatic')
            - 'parent': int | None (parent part_id, None for base)
            - 'joint_origin': tuple (x, y, z)
            - 'joint_axis': tuple (x, y, z)
            - 'joint_limits': tuple (lower, upper)
            - 'material': str
            - 'density': float
        global_scale: Global scale factor.

    Returns:
        ArticulatedAsset ready for URDF generation.
    """
    asset = ArticulatedAsset(name=name, global_scale=global_scale)

    for pid, spec in sorted(parts.items()):
        link_name = spec.get("name", f"link_{pid}")
        material = MaterialProperties(
            name=spec.get("material", "Default"),
            density=spec.get("density", 1000.0),
        )

        link = LinkConfig(
            name=link_name,
            mesh_path=spec.get("mesh_path"),
            material=material,
        )
        asset.links.append(link)

        parent_id = spec.get("parent")
        if parent_id is not None:
            parent_spec = parts[parent_id]
            parent_name = parent_spec.get("name", f"link_{parent_id}")

            joint = JointConfig(
                name=f"joint_{parent_id}_{pid}",
                joint_type=spec.get("joint_type", "fixed"),
                parent_link=parent_name,
                child_link=link_name,
                origin=spec.get("joint_origin", (0.0, 0.0, 0.0)),
                axis=spec.get("joint_axis", (0.0, 0.0, 1.0)),
                lower_limit=spec.get("joint_limits", (0.0, 0.0))[0],
                upper_limit=spec.get("joint_limits", (0.0, 0.0))[1],
            )
            asset.joints.append(joint)

    return asset
