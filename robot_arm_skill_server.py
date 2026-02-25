from flask import Flask, request, jsonify
from threading import Lock

from dobot_pos import DobotInspector

app = Flask(__name__)
SKILL_EXEC_LOCK = Lock()


def execute_defect_detection_skill(target_name: str) -> dict:
    with SKILL_EXEC_LOCK:
        try:
            print(f"[Robot Arm] 开始执行缺陷检测任务: {target_name}")
            inspector = DobotInspector()
            inspection = inspector.run_inspection(target_name=target_name)

            if inspection["ok"]:
                return {
                    "ok": True,
                    "data": f"机械臂已完成对 {target_name} 的多视角巡检。",
                    "images": inspection.get("images", {}),
                    "results": inspection.get("results", {}),
                }

            return {
                "ok": False,
                "error": inspection.get("error", "巡检失败"),
                "images": inspection.get("images", {}),
                "results": inspection.get("results", {}),
            }
        except Exception as e:
            return {"ok": False, "error": f"机械臂执行异常: {str(e)}"}


@app.route("/skill/execute", methods=["POST"])
def handle_skill_request():
    payload = request.json or {}
    print(f"\n[HTTP Request] 收到技能执行请求: {payload}")

    skill_request = payload.get("skill_request", {})
    skill_code = skill_request.get("skill_code", "")
    args = skill_request.get("args", {})

    if skill_code == "robot_arm.inspection.detect_defect":
        target_name = args.get("target_name", "unknown_object")
        result = execute_defect_detection_skill(target_name)
        return jsonify(result), 200 if result.get("ok") else 500

    return jsonify({"ok": False, "error": f"不支持的技能指令: {skill_code}"}), 400


if __name__ == "__main__":
    print("机械臂 Skill Server 已启动，支持 detect_defect 技能，监听端口 5000...")
    app.run(host="0.0.0.0", port=5000)
