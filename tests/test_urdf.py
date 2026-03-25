"""Tests for URDF generation."""

import xml.etree.ElementTree as ET

import pytest

from simart.urdf.generator import (
    ArticulatedAsset,
    JointConfig,
    LinkConfig,
    MaterialProperties,
    URDFGenerator,
    build_asset_from_parts,
)


class TestURDFGenerator:
    def test_basic_urdf(self):
        """Generate a valid URDF with one link."""
        asset = ArticulatedAsset(
            name="test_robot",
            links=[LinkConfig(name="base_link")],
        )
        gen = URDFGenerator()
        urdf = gen.generate(asset)

        # Should be valid XML
        root = ET.fromstring(urdf)
        assert root.tag == "robot"
        assert root.attrib["name"] == "test_robot"

        links = root.findall("link")
        assert len(links) == 1
        assert links[0].attrib["name"] == "base_link"

    def test_revolute_joint(self):
        """Generate URDF with a revolute joint."""
        asset = ArticulatedAsset(
            name="hinge",
            links=[
                LinkConfig(name="base"),
                LinkConfig(name="door"),
            ],
            joints=[
                JointConfig(
                    name="hinge_joint",
                    joint_type="revolute",
                    parent_link="base",
                    child_link="door",
                    axis=(0, 0, 1),
                    lower_limit=-1.57,
                    upper_limit=0.0,
                ),
            ],
        )
        gen = URDFGenerator()
        urdf = gen.generate(asset)

        root = ET.fromstring(urdf)
        joints = root.findall("joint")
        assert len(joints) == 1
        assert joints[0].attrib["type"] == "revolute"

        axis = joints[0].find("axis")
        assert axis is not None
        assert "0 0 1" in axis.attrib["xyz"]

        limit = joints[0].find("limit")
        assert limit is not None
        assert float(limit.attrib["lower"]) == pytest.approx(-1.57)

    def test_fixed_joint_no_axis(self):
        """Fixed joints should not have axis or limit elements."""
        asset = ArticulatedAsset(
            name="fixed",
            links=[
                LinkConfig(name="a"),
                LinkConfig(name="b"),
            ],
            joints=[
                JointConfig(
                    name="fixed_joint",
                    joint_type="fixed",
                    parent_link="a",
                    child_link="b",
                ),
            ],
        )
        gen = URDFGenerator()
        urdf = gen.generate(asset)

        root = ET.fromstring(urdf)
        joint = root.find("joint")
        assert joint.find("axis") is None
        assert joint.find("limit") is None

    def test_prismatic_joint(self):
        """Generate URDF with a prismatic (sliding) joint."""
        asset = ArticulatedAsset(
            name="slider",
            links=[
                LinkConfig(name="base"),
                LinkConfig(name="drawer"),
            ],
            joints=[
                JointConfig(
                    name="slide_joint",
                    joint_type="prismatic",
                    parent_link="base",
                    child_link="drawer",
                    axis=(0, 1, 0),
                    lower_limit=0.0,
                    upper_limit=0.3,
                ),
            ],
        )
        gen = URDFGenerator()
        urdf = gen.generate(asset)

        root = ET.fromstring(urdf)
        joint = root.find("joint")
        assert joint.attrib["type"] == "prismatic"

    def test_mesh_reference(self):
        """Links with mesh paths should include mesh geometry."""
        asset = ArticulatedAsset(
            name="meshed",
            links=[
                LinkConfig(name="link0", mesh_path="meshes/part_0.obj"),
            ],
        )
        gen = URDFGenerator()
        urdf = gen.generate(asset)

        root = ET.fromstring(urdf)
        mesh = root.find(".//mesh")
        assert mesh is not None
        assert mesh.attrib["filename"] == "meshes/part_0.obj"

    def test_material_color(self):
        """Material colors should be included."""
        mat = MaterialProperties(name="Red", color=(1.0, 0.0, 0.0, 1.0))
        asset = ArticulatedAsset(
            name="colored",
            links=[LinkConfig(name="link0", material=mat)],
        )
        gen = URDFGenerator()
        urdf = gen.generate(asset)

        root = ET.fromstring(urdf)
        color = root.find(".//color")
        assert color is not None
        assert "1.0 0.0 0.0 1.0" in color.attrib["rgba"]


class TestBuildAssetFromParts:
    def test_basic_build(self):
        parts = {
            0: {
                "name": "base",
                "joint_type": "fixed",
                "parent": None,
                "material": "Wood",
            },
            1: {
                "name": "door",
                "joint_type": "revolute",
                "parent": 0,
                "joint_origin": (0.0, 0.0, 0.5),
                "joint_axis": (0, 0, 1),
                "joint_limits": (-1.57, 0.0),
            },
        }
        asset = build_asset_from_parts("cabinet", parts)
        assert asset.name == "cabinet"
        assert len(asset.links) == 2
        assert len(asset.joints) == 1
        assert asset.joints[0].parent_link == "base"
        assert asset.joints[0].child_link == "door"
