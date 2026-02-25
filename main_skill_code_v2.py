import argparse
import json
import os
import time
import urllib.error
import urllib.request
from typing import Dict, List


DEFAULT_USER_TASKS = [
    {"instruction": "This thing is too hard.", "image_path": "zaqiang.jpg"},
    {
        "instruction": "Could you check this part for defects?",
        "image_path": "image.jpg",
        "nav_target": "['assembly_point']",
    },
    {"instruction": "I need a cutting machine to cut this.", "image_path": "gangguan.jpg"},
]


class SkillCodeHTTPClient:
    """Minimal HTTP client for posting skill-code commands to real robot gateways."""

    def __init__(self, timeout_sec: int = 20):
        self.timeout_sec = timeout_sec
        self.api_token = os.getenv("SKILL_API_TOKEN", "").strip()

    def post_json(self, url: str, payload: Dict) -> Dict:
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_token:
            headers["Authorization"] = f"Bearer {self.api_token}"

        req = urllib.request.Request(url=url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                status = getattr(resp, "status", 200)
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            return {"ok": False, "status": e.code, "error": err_body}
        except urllib.error.URLError as e:
            return {"ok": False, "status": 0, "error": str(e)}
        except Exception as e:
            return {"ok": False, "status": 0, "error": str(e)}

        try:
            parsed = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            parsed = {"raw_text": raw}

        return {"ok": 200 <= status < 300, "status": status, "data": parsed}


class RealRobotSkillEnvironment:
    """
    Real-robot execution environment via skill-code API.
    Keep the same execute_command(robot_name, action, *args) interface as SimEnvironment.
    """

    def __init__(self, dry_run: bool = True, timeout_sec: int = 20):
        self.running = True
        self.command_log = ["System Ready."]
        self.dry_run = dry_run
        self.client = SkillCodeHTTPClient(timeout_sec=timeout_sec)

        # Configure these in your shell before live run.
        # 【修改点 1】：为 robot_arm 增加了本地 Flask 默认测试地址
        self.robot_endpoints = {
            "robot_dog": os.getenv("ROBOT_DOG_SKILL_URL", "").strip(),
            "humanoid": os.getenv("HUMANOID_SKILL_URL", "").strip(),
            "robot_arm": os.getenv("ROBOT_ARM_SKILL_URL", "http://127.0.0.1:5000/skill/execute").strip(),
        }

        # skill code builders: one robot action -> one skill payload format
        self.skill_code_builders = {
            "robot_dog": {
                "move_to": self._build_dog_move_to_skill,
            },
            "humanoid": {
                "pick_up": self._build_humanoid_pick_up_skill,
            },
            "robot_arm": {
                "detect_defect": self._build_robot_arm_detect_defect_skill,
            },
        }

    def _build_dog_move_to_skill(self, location_name: str) -> Dict:
        return {
            "skill_code": "robot_dog.navigation.move_to",
            "args": {"location_name": location_name},
        }

    def _build_humanoid_pick_up_skill(self, item_name: str) -> Dict:
        return {
            "skill_code": "humanoid.manipulation.pick_up",
            "args": {"item_name": item_name},
        }

    def _build_robot_arm_detect_defect_skill(self, target_name: str = "current_object") -> Dict:
        return {
            "skill_code": "robot_arm.inspection.detect_defect",
            "args": {"target_name": target_name},
        }

    def execute_command(self, robot_name: str, action: str, *args) -> str:
        robot_key = (robot_name or "").lower().replace(" ", "_")
        if robot_key not in self.skill_code_builders:
            return f"Error: Robot '{robot_name}' not configured for skill code execution."

        action_map = self.skill_code_builders[robot_key]
        if action not in action_map:
            return f"Error: Action '{action}' is not supported by {robot_key} skill code map."

        try:
            skill_payload = action_map[action](*args)
        except TypeError as e:
            return f"Error: Invalid params for action '{action}': {e}"
        except Exception as e:
            return f"Error: Failed building skill code payload: {e}"

        envelope = {
            "robot_name": robot_key,
            "action": action,
            "skill_request": skill_payload,
            "sent_at": int(time.time()),
        }

        if self.dry_run:
            return f"DRY_RUN | {json.dumps(envelope, ensure_ascii=False)}"

        endpoint = self.robot_endpoints.get(robot_key, "")
        if not endpoint:
            return f"Error: Missing endpoint for {robot_key}. Set env var for skill URL."

        print(f"\n[HTTP] POST to {endpoint} \nPayload: {json.dumps(envelope, indent=2)}")
        response = self.client.post_json(endpoint, envelope)
        if response.get("ok"):
            return f"OK({response.get('status')}): {response.get('data')}"
        return f"FAIL({response.get('status')}): {response.get('error', response.get('data'))}"


def llm_integrated_skill_controller(env: RealRobotSkillEnvironment, user_tasks: List[Dict] = None, task_interval_sec: float = 5.0):
    # Lazy imports so CLI/help can still run even if model dependencies are missing.
    from action_analyzer import ActionAnalyzer
    from intent_router import IntentRouter
    from main_kg_pipeline import ToolAnalyzer
    from robot_allocator import RobotAllocator

    env.command_log.append("Loading All AI Modules...")
    print("[System] Loading Vision, KG, Router, and LLM Modules...")

    router = IntentRouter()
    tool_analyzer = ToolAnalyzer()
    analyzer = ActionAnalyzer()
    allocator = RobotAllocator()

    time.sleep(2)
    env.command_log.append("System Ready. Listening...")

    tasks = user_tasks or DEFAULT_USER_TASKS
    for task in tasks:
        if not env.running:
            break

        time.sleep(max(0.0, task_interval_sec))
        instruction = task["instruction"]
        image_path = task.get("image_path", "")

        print("\n=======================================================")
        print(f"Task Input | Voice: '{instruction}' | Image: {image_path}")
        print("=======================================================")

        print("\n[Layer 0: Intent Routing]")
        intent = router.route_intent(instruction, image_path)
        print(f"Intent Detected: {intent}")
        env.command_log.append(f"User: '{instruction[:15]}...'")
        env.command_log.append(f"Intent: {intent}")

        if intent == "NAVIGATION":
            print("\n[Layer 1: Tool Analysis - SKIPPED]")
            targets_str = task.get("nav_target", "[]")
            enhanced_instruction = instruction
        else:
            print("\n[Layer 1: Tool Analysis]")
            tool_info = tool_analyzer.analyze_required_tool(image_path, instruction)
            target_tool = tool_info.get("name", "Unknown_Tool")
            print(f"Required Tool Decided: {target_tool}")

            targets_str = f"['{target_tool}']"
            enhanced_instruction = f"{instruction}. Please fetch the {target_tool} for the worker."
            env.command_log.append(f"Tool: {target_tool}")

        print("\n[Layer 2: Action Parsing]")
        action_plan = analyzer.analyze_intent(enhanced_instruction, targets_str)
        print(f"Action Plan Decided: {action_plan}")

        print("\n[Layer 3: Robot Allocation]")
        final_command = allocator.allocate(action_plan)
        print(f"Allocation Decided: {final_command}")

        robot_name = final_command.get("robot_name", "unknown")
        action = final_command.get("action", "unknown")
        params = final_command.get("params", [])

        env.command_log.append(f"Cmd: {robot_name} -> {action}")

        print("\n[Execution Level - Skill Code]")
        result = env.execute_command(robot_name, action, *params)
        env.command_log.append(f"Res: {result}")
        print(f"Robot Runtime Result: {result}")


def parse_args():
    parser = argparse.ArgumentParser(description="Main skill-code integration for real robots.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Send real HTTP requests to robot skill endpoints. Default is dry-run.",
    )
    parser.add_argument(
        "--task-interval",
        type=float,
        default=5.0,
        help="Seconds between tasks.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=20,
        help="HTTP timeout seconds for skill-code calls.",
    )
    # 【修改点 2】：增加了一个快速测试模式的参数
    parser.add_argument(
        "--test-arm",
        action="store_true",
        help="Bypass AI logic and directly test the robot_arm HTTP connection.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    env = RealRobotSkillEnvironment(dry_run=not args.live, timeout_sec=args.timeout)
    
    # 【修改点 3】：如果有 --test-arm，则跳过大模型，直接发送指令
    if args.test_arm:
        print("\n=== [TEST MODE] Direct Robot Arm Connection Test ===")
        if env.dry_run:
            print("⚠️ Warning: Currently in DRY_RUN mode. The request won't actually be sent.")
            print("👉 Recommendation: Use 'python main_skill_code.py --test-arm --live' to send real HTTP request.\n")
        
        # 模拟大模型已经得出了需要进行缺陷检测的结论
        result = env.execute_command("robot_arm", "detect_defect", "current_object")
        print(f"\nFinal Result:\n{result}\n")
    else:
        llm_integrated_skill_controller(env, task_interval_sec=args.task_interval)
