from dobot_api import DobotApiDashboard
import os
import re
import time
import cv2


def _safe_int(raw, default):
    try:
        return int(raw)
    except (TypeError, ValueError):
        return default


def _safe_float(raw, default):
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


def resolve_camera_source(raw):
    raw = str(raw).strip()
    if re.fullmatch(r"-?\d+", raw):
        return int(raw)
    return raw


DEFAULT_IMAGE_SAVE_DIR = os.getenv("IMAGE_SAVE_DIR", "defect_images")
DEFAULT_ROBOT_IP = os.getenv("ROBOT_IP", "192.168.5.1")
DEFAULT_ROBOT_PORT = _safe_int(os.getenv("ROBOT_PORT"), 29999)
DEFAULT_CAMERA_SOURCE = resolve_camera_source(os.getenv("CAMERA_SOURCE", "4"))

DEFAULT_SPEED_FACTOR = _safe_int(os.getenv("SPEED_FACTOR"), 30)
DEFAULT_ARM_SETTLE_S = _safe_float(os.getenv("ARM_SETTLE_S"), 0.8)
DEFAULT_MOVE_TIMEOUT_S = _safe_float(os.getenv("MOVE_TIMEOUT_S"), 60)
DEFAULT_CAMERA_WARMUP_S = _safe_float(os.getenv("CAMERA_WARMUP_S"), 2.0)
DEFAULT_CAMERA_FLUSH_FRAMES = _safe_int(os.getenv("CAMERA_FLUSH_FRAMES"), 12)
DEFAULT_JOINT_TOLERANCE_DEG = _safe_float(os.getenv("JOINT_TOLERANCE_DEG"), 2.0)

DEFAULT_JOINTS_POINTS = {
    "top": [-78.52, 18.439, -84.13, -23.7, 91.239, 100.59],
    "right": [-132.2, -60.57, -37.15, -69.18, 140.03, 8.6435],
    "left": [-16.82, -70.73, -26.19, -81.04, 62, 272.76],
    "front": [-79.55, -35.76, -15.06, -62.14, 88.59, 91.53],
    "back": [-48.63, 83.18, -120.7, -27.43, 77.52, 125.61],
}

DEFAULT_INSPECTION_ORDER = ["top", "right", "left", "front", "back"]


class DobotInspector:
    def __init__(
        self,
        robot_ip=DEFAULT_ROBOT_IP,
        robot_port=DEFAULT_ROBOT_PORT,
        camera_source=DEFAULT_CAMERA_SOURCE,
        image_save_dir=DEFAULT_IMAGE_SAVE_DIR,
        joints_points=None,
        inspection_order=None,
        speed_factor=DEFAULT_SPEED_FACTOR,
        arm_settle_s=DEFAULT_ARM_SETTLE_S,
        move_timeout_s=DEFAULT_MOVE_TIMEOUT_S,
        camera_warmup_s=DEFAULT_CAMERA_WARMUP_S,
        camera_flush_frames=DEFAULT_CAMERA_FLUSH_FRAMES,
        joint_tolerance_deg=DEFAULT_JOINT_TOLERANCE_DEG,
    ):
        self.robot_ip = robot_ip
        self.robot_port = robot_port
        self.camera_source = camera_source
        self.image_save_dir = image_save_dir
        self.joints_points = joints_points or DEFAULT_JOINTS_POINTS
        self.inspection_order = inspection_order or DEFAULT_INSPECTION_ORDER

        self.speed_factor = speed_factor
        self.arm_settle_s = arm_settle_s
        self.move_timeout_s = move_timeout_s
        self.camera_warmup_s = camera_warmup_s
        self.camera_flush_frames = camera_flush_frames
        self.joint_tolerance_deg = joint_tolerance_deg

        self.dash = None
        self.camera = None

        os.makedirs(self.image_save_dir, exist_ok=True)

    @staticmethod
    def parse_cmd_resp(resp: str):
        if not resp:
            return None, None
        nums = [int(x) for x in re.findall(r"-?\d+", str(resp))]
        if not nums:
            return None, None
        error_id = nums[0]
        value_id = nums[1] if len(nums) > 1 else None
        return error_id, value_id

    @staticmethod
    def parse_angles(resp: str):
        if not resp:
            return None
        nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", str(resp))]
        if len(nums) < 7:
            return None
        error_id = int(nums[0])
        if error_id != 0:
            return None
        return nums[1:7]

    @staticmethod
    def angle_diff_deg(a, b):
        raw = abs(a - b) % 360.0
        return min(raw, 360.0 - raw)

    @staticmethod
    def sanitize_name(raw: str):
        text = str(raw or "").strip()
        text = re.sub(r"[^0-9A-Za-z_\-]+", "_", text)
        text = text.strip("_")
        return text or "target"

    def connect(self):
        if self.camera is None:
            self.camera = cv2.VideoCapture(self.camera_source)
            time.sleep(self.camera_warmup_s)
            if not self.camera.isOpened():
                raise RuntimeError(f"无法打开摄像头: {self.camera_source}")
            if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
                self.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if self.dash is None:
            self.dash = DobotApiDashboard(self.robot_ip, self.robot_port)
            self.dash.RequestControl()
            self.dash.ClearError()
            self.dash.EnableRobot()
            time.sleep(1)
            self.dash.SpeedFactor(self.speed_factor)

    def close(self):
        if self.dash is not None:
            self.dash.close()
            self.dash = None
        if self.camera is not None:
            self.camera.release()
            self.camera = None

    def wait_done(self, cmd_id: int, timeout_s=None):
        timeout_s = timeout_s or self.move_timeout_s
        if not cmd_id:
            return False

        t0 = time.time()
        while True:
            cur_err, cur_id = self.parse_cmd_resp(self.dash.GetCurrentCommandID())
            mode_err, robot_mode = self.parse_cmd_resp(self.dash.RobotMode())

            if cur_err == 0 and mode_err == 0 and cur_id is not None and robot_mode is not None:
                if cur_id >= cmd_id and robot_mode == 5:
                    return True
                if robot_mode == 9:
                    return False

            if time.time() - t0 > timeout_s:
                return False
            time.sleep(0.1)

    def move_to_joints(self, target_joints):
        resp = self.dash.MovJ(*target_joints, 1)
        err, cmd_id = self.parse_cmd_resp(resp)
        if err != 0 or not cmd_id:
            return False, f"运动指令下发失败: {resp}"
        if not self.wait_done(cmd_id):
            return False, f"运动超时或失败: cmd_id={cmd_id}"
        return True, None

    def verify_joint_reached(self, target_joints):
        angle_resp = self.dash.GetAngle()
        actual = self.parse_angles(angle_resp)
        if actual is None:
            return False, f"无法解析当前关节角: {angle_resp}"

        diffs = [self.angle_diff_deg(a, t) for a, t in zip(actual, target_joints)]
        max_diff = max(diffs)
        if max_diff > self.joint_tolerance_deg:
            diff_text = ", ".join([f"{d:.2f}" for d in diffs])
            return False, f"关节未到位，误差(度)=[{diff_text}]，阈值={self.joint_tolerance_deg}"
        return True, None

    def capture_latest_image(self, pos_name: str, prefix: str = ""):
        if self.camera is None or not self.camera.isOpened():
            return False, None, "摄像头未就绪"

        for _ in range(self.camera_flush_frames):
            self.camera.grab()

        ret, frame = False, None
        for _ in range(3):
            ret, frame = self.camera.read()
            if not ret or frame is None:
                time.sleep(0.03)

        if not ret or frame is None:
            return False, None, "无法从摄像头获取最新图像"

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        safe_prefix = self.sanitize_name(prefix) if prefix else ""
        tag = f"{safe_prefix}_{pos_name}" if safe_prefix else pos_name
        filename = os.path.join(self.image_save_dir, f"{tag}_{timestamp}.jpg")
        ok = cv2.imwrite(filename, frame)
        if not ok:
            return False, None, f"图像写盘失败: {filename}"
        return True, filename, None

    def inspect_position_from_top(self, pos_name: str, image_prefix: str = ""):
        target_joints = self.joints_points[pos_name]
        top_joints = self.joints_points["top"]
        moved_to_target = False

        try:
            ok, err = self.move_to_joints(target_joints)
            if not ok:
                return {"ok": False, "path": None, "error": err}
            moved_to_target = True

            time.sleep(self.arm_settle_s)
            ok, err = self.verify_joint_reached(target_joints)
            if not ok:
                return {"ok": False, "path": None, "error": err}

            ok, path, err = self.capture_latest_image(pos_name, image_prefix)
            return {"ok": ok, "path": path, "error": err}
        finally:
            if moved_to_target:
                self.move_to_joints(top_joints)

    def run_inspection(self, target_name: str = "", positions=None):
        positions = positions or self.inspection_order
        results = {}
        images = {}

        if "top" not in self.joints_points:
            raise RuntimeError("缺少 top 关节点配置。")

        for pos in positions:
            if pos not in self.joints_points:
                raise RuntimeError(f"未配置关节点: {pos}")

        try:
            self.connect()

            ok, err = self.move_to_joints(self.joints_points["top"])
            if not ok:
                return {"ok": False, "error": err, "results": {}, "images": {}}
            time.sleep(self.arm_settle_s)

            ok, err = self.verify_joint_reached(self.joints_points["top"])
            if not ok:
                return {"ok": False, "error": err, "results": {}, "images": {}}

            if "top" in positions:
                top_result = {}
                ok, path, err = self.capture_latest_image("top", target_name)
                top_result["ok"] = ok
                top_result["path"] = path
                top_result["error"] = err
                results["top"] = top_result
                if ok:
                    images["top"] = path

            for pos in positions:
                if pos == "top":
                    continue
                item = self.inspect_position_from_top(pos, target_name)
                results[pos] = item
                if item["ok"]:
                    images[pos] = item["path"]

            all_ok = all(item["ok"] for item in results.values()) if results else False
            return {
                "ok": all_ok,
                "results": results,
                "images": images,
                "error": None if all_ok else "部分或全部视角巡检失败",
            }
        finally:
            self.close()


def main():
    inspector = DobotInspector()
    result = inspector.run_inspection()

    print("\n--- 巡检完成，结果汇总 ---")
    for pos in DEFAULT_INSPECTION_ORDER:
        item = result.get("results", {}).get(pos)
        if not item:
            print(f"  - {pos}: 未执行")
            continue
        status = "成功" if item["ok"] else "失败"
        print(f"  - {pos}: {status}  {item.get('path') or item.get('error')}")

    if not result["ok"]:
        print(f"\n[错误] {result.get('error')}")


if __name__ == "__main__":
    main()
