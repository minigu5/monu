"""바퀴-다리 로봇 USD 생성기. 모터 4·6·8개 구조를 같은 치수·같은 부품 무게로 만든다.

4모터: 다리를 수직 직선 관절(prismatic)로 단순화(Ascento식 링크는 바퀴가 거의 수직으로 움직임).
6모터: 고관절 pitch + 무릎 + 바퀴. 8모터: 6모터에 고관절 roll 추가.
링크·관절 설명은 표준 라이브러리만, USD 쓰기만 pxr을 쓴다.
"""

import math
from pathlib import Path

# 치수 [m]
THIGH = 0.22
SHANK = 0.22
WHEEL_R = 0.10
WHEEL_W = 0.045
HIP_Y = 0.15  # 몸통 중심 → 고관절
LEG_Y = 0.04  # 고관절 → 다리 평면
BASE = (0.30, 0.24, 0.14)
STAND = 0.6  # 서 있을 때 고관절 각 [rad], 무릎은 -2*STAND
LEG_LEN = (THIGH + SHANK) * math.cos(STAND)
STAND_HEIGHT = LEG_LEN + WHEEL_R  # 고관절(=몸통 중심) 높이

# 무게 [kg]
M_BASE = 7.5  # 프레임·배터리·컴퓨터·센서
M_MOTOR_L = 0.88  # RobStride 03급(다리)
M_MOTOR_W = 0.4  # RobStride 02급(바퀴)
M_THIGH, M_SHANK, M_WHEEL = 0.5, 0.35, 0.5

# 모터 한계 (시판 사양 기준, 실측 아님)
LEG_TORQUE, LEG_SPEED = 60.0, 20.4
WHEEL_TORQUE, WHEEL_SPEED = 17.0, 40.0
# 4모터: 서 있는 자세에서 모터 토크 → 직선 힘 환산 팔 길이 [m]
LEVER = (THIGH + SHANK) * math.sin(STAND)


# 바퀴 모터 후보 (순간 최고 N·m, 무부하 rad/s, 무게 kg) — RobStride 표기 사양(2026-12 조사)
WHEEL_MOTORS = {"rs02": (17.0, 43.0, 0.405), "rs06": (36.0, 50.0, 0.621)}


def links_joints(motors: int, wheel_motor: str = "rs02"):
    """(links, joints). link = (이름, 무게, 모양, 크기, 모양 중심, 월드 위치), joint = (이름, 종류, 부모, 자식, 축, 하한, 상한)."""
    assert motors in (4, 6, 8)
    # 고관절 모터는 몸통에 붙는다
    n_body_motors = {4: 2, 6: 2, 8: 4}[motors]
    links = [("base", M_BASE + n_body_motors * M_MOTOR_L, "box", BASE, (0, 0, 0), (0, 0, 0))]
    joints = []
    wheel = M_WHEEL + WHEEL_MOTORS[wheel_motor][2]
    for s, sign in (("L", 1), ("R", -1)):
        parent, y = "base", sign * (HIP_Y + LEG_Y)
        if motors == 8:
            links.append((f"{s}_hip", 0.3, "box", (0.08, 0.05, 0.08), (0, 0, 0), (0, sign * HIP_Y, 0)))
            joints.append((f"{s}_roll_joint", "revolute", "base", f"{s}_hip", "X", -0.5, 0.5))
            parent = f"{s}_hip"
        if motors == 4:
            # 직선 다리: 관절값 0 = 서 있는 길이, +는 굽힘(바퀴가 올라감)
            links.append((f"{s}_shank", M_THIGH + M_SHANK, "box", (0.05, 0.03, 0.20), (0, 0, 0.12), (0, y, -LEG_LEN)))
            joints.append((f"{s}_leg_joint", "prismatic", parent, f"{s}_shank", "Z", LEG_LEN - 0.43, LEG_LEN - 0.17))
            axle = (0, y, -LEG_LEN)
        else:
            links.append((f"{s}_thigh", M_THIGH + M_MOTOR_L, "box", (0.05, 0.035, THIGH - 0.03), (0, 0, -THIGH / 2), (0, y, 0)))
            joints.append((f"{s}_hip_joint", "revolute", parent, f"{s}_thigh", "Y", -1.2, 2.0))
            links.append((f"{s}_shank", M_SHANK, "box", (0.04, 0.03, SHANK - 0.07), (0, 0, -(SHANK - 0.07) / 2), (0, y, -THIGH)))
            joints.append((f"{s}_knee_joint", "revolute", f"{s}_thigh", f"{s}_shank", "Y", -2.6, -0.2))
            axle = (0, y, -THIGH - SHANK)
        links.append((f"{s}_wheel", wheel, "wheel", (WHEEL_R, WHEEL_W), (0, 0, 0), axle))
        joints.append((f"{s}_wheel_joint", "revolute", f"{s}_shank", f"{s}_wheel", "Y", None, None))
    return links, joints


def write_usd(motors: int, out_dir: Path, wheel_motor: str = "rs02") -> str:
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"monu{motors}_{wheel_motor}.usda"
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Robot").GetPrim()
    stage.SetDefaultPrim(root)
    UsdPhysics.ArticulationRootAPI.Apply(root)

    links, joints = links_joints(motors, wheel_motor)
    pos = {}
    for name, m, shape, size, center, world in links:
        pos[name] = world
        prim = UsdGeom.Xform.Define(stage, f"/Robot/{name}")
        prim.AddTranslateOp().Set(Gf.Vec3d(*world))
        UsdPhysics.RigidBodyAPI.Apply(prim.GetPrim())
        mass = UsdPhysics.MassAPI.Apply(prim.GetPrim())
        mass.CreateMassAttr(m)
        mass.CreateCenterOfMassAttr(Gf.Vec3f(*center))
        if shape == "wheel":
            r, w = size
            side = m * (3 * r * r + w * w) / 12
            inertia = (side, m * r * r / 2, side)
            geo = UsdGeom.Cylinder.Define(stage, f"/Robot/{name}/geom")
            geo.CreateAxisAttr("Y")
            geo.CreateRadiusAttr(r)
            geo.CreateHeightAttr(w)
            geo.CreateExtentAttr([(-r, -w / 2, -r), (r, w / 2, r)])
        else:
            x, y, z = size
            inertia = (m * (y * y + z * z) / 12, m * (x * x + z * z) / 12, m * (x * x + y * y) / 12)
            geo = UsdGeom.Cube.Define(stage, f"/Robot/{name}/geom")
            geo.CreateSizeAttr(1.0)
            geo.AddTranslateOp().Set(Gf.Vec3d(*center))
            geo.AddScaleOp().Set(Gf.Vec3f(*size))
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia))
        mass.CreatePrincipalAxesAttr(Gf.Quatf(1.0))
        UsdPhysics.CollisionAPI.Apply(geo.GetPrim())

    UsdGeom.Scope.Define(stage, "/Robot/joints")
    for name, kind, parent, child, axis, lo, hi in joints:
        cls = UsdPhysics.PrismaticJoint if kind == "prismatic" else UsdPhysics.RevoluteJoint
        j = cls.Define(stage, f"/Robot/joints/{name}")
        j.CreateBody0Rel().SetTargets([f"/Robot/{parent}"])
        j.CreateBody1Rel().SetTargets([f"/Robot/{child}"])
        j.CreateAxisAttr(axis)
        j.CreateLocalPos0Attr(Gf.Vec3f(*(c - p for c, p in zip(pos[child], pos[parent]))))
        j.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
        j.CreateLocalRot0Attr(Gf.Quatf(1.0))
        j.CreateLocalRot1Attr(Gf.Quatf(1.0))
        if lo is not None:
            scale = 1.0 if kind == "prismatic" else 180.0 / math.pi  # USD 회전 한계는 도(degree)
            j.CreateLowerLimitAttr(lo * scale)
            j.CreateUpperLimitAttr(hi * scale)
        drive = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "linear" if kind == "prismatic" else "angular")
        drive.CreateStiffnessAttr(0.0)
        drive.CreateDampingAttr(0.0)

    text = stage.GetRootLayer().ExportToString()
    if not path.exists() or path.read_text() != text:
        path.write_text(text)
    return str(path)


def total_mass(motors: int) -> float:
    return sum(link[1] for link in links_joints(motors)[0])


if __name__ == "__main__":
    for n in (4, 6, 8):
        print(n, "motors:", round(total_mass(n), 2), "kg, stand height", round(STAND_HEIGHT, 3), "m")
