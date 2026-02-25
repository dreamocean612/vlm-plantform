import os
import threading
import time
import argparse
import torch

from robot_env import SimEnvironment
from action_analyzer import ActionAnalyzer
from robot_allocator import RobotAllocator
from main_kg_pipeline import ToolAnalyzer
from intent_router import IntentRouter


def load_tasks_from_order(order_file: str, data_dir: str):
    """
    读取 order.txt，按“两行一组”解析：
      - 第1行：imageX.jpg
      - 第2行：instruction
    中间允许有空行。
    """
    if not os.path.exists(order_file):
        raise FileNotFoundError(f"order_file not found: {order_file}")
    if not os.path.isdir(data_dir):
        raise NotADirectoryError(f"data_dir not found: {data_dir}")

    with open(order_file, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f.readlines()]

    # 去掉空行
    lines = [ln for ln in lines if ln]

    if len(lines) % 2 != 0:
        # 最后少一行说明格式不完整
        raise ValueError(
            f"order.txt format error: non-empty line count={len(lines)} is not even. "
            f"Expect pairs of (image, instruction)."
        )

    tasks = []
    for i in range(0, len(lines), 2):
        image_name = lines[i]
        instruction = lines[i + 1]

        image_path = os.path.join(data_dir, image_name)
        tasks.append(
            {
                "instruction": instruction,
                "image_path": image_path,
                # 先留空：如果你未来的 order.txt 加了导航类任务，可以扩展这里
                "nav_target": "[]",
            }
        )
    return tasks


def llm_integrated_simulator(env: SimEnvironment, tasks):
    env.command_log.append("Loading All AI Modules...")
    print("[System] Loading Vision, KG, Router, and LLM Modules...")

    router = IntentRouter()
    tool_analyzer = ToolAnalyzer()
    analyzer = ActionAnalyzer()
    allocator = RobotAllocator()

    time.sleep(1)
    env.command_log.append("System Ready. Listening...")

    for idx, task in enumerate(tasks, start=1):
        try:
            time.sleep(1)  # 你也可以改回 5 秒

            instruction = task["instruction"]
            image_path = task.get("image_path", "")
            nav_target = task.get("nav_target", "[]")

            print(f"\n=======================================================")
            print(f"[TEST {idx}/{len(tasks)}] Voice: '{instruction}'")
            print(f"[TEST {idx}/{len(tasks)}] Image: {image_path}")
            print(f"=======================================================")

            if image_path and not os.path.exists(image_path):
                warn = f"❌ Missing image: {image_path} (skip)"
                print(warn)
                env.command_log.append(warn)
                continue

            # Layer 0: Intent Routing (传入图片)
            print("\n[Layer 0: Intent Routing]")
            intent = router.route_intent(instruction, image_path)
            print(f"✅ Intent Detected: {intent}")
            env.command_log.append(f"User: '{instruction[:25]}...'")
            env.command_log.append(f"Intent: {intent}")

            # Intent 分支
            if intent == "NAVIGATION":
                print("\n[Layer 1: Tool Analysis - SKIPPED]")
                target_tool = "None"

                # 如果你未来在 instruction 里写了类似 “assembly point”，可以在这里做简单兜底
                if nav_target == "[]" and "assembly" in instruction.lower():
                    nav_target = "['assembly_point']"

                targets_str = nav_target
                enhanced_instruction = instruction

            else:
                print("\n[Layer 1: Tool Analysis]")
                tool_info = tool_analyzer.analyze_required_tool(image_path, instruction)
                target_tool = tool_info.get("name", "Unknown_Tool")
                print(f"✅ Required Tool Decided: {target_tool}")

                targets_str = f"['{target_tool}']"
                enhanced_instruction = f"{instruction}. Please fetch the {target_tool} for the worker."
                env.command_log.append(f"Tool: {target_tool}")

            # Layer 2: Action Parsing
            print("\n[Layer 2: Action Parsing]")
            action_plan = analyzer.analyze_intent(enhanced_instruction, targets_str)
            print(f"✅ Action Plan Decided: {action_plan}")

            # Layer 3: Robot Allocation
            print("\n[Layer 3: Robot Allocation]")
            final_command = allocator.allocate(action_plan)
            print(f"✅ Allocation Decided: {final_command}")

            robot_name = final_command.get("robot_name", "unknown")
            action = final_command.get("action", "unknown")
            params = final_command.get("params", [])

            env.command_log.append(f"Cmd: {robot_name} -> {action}")

            # Execute
            print("\n[Execution Level]")
            result = env.execute_command(robot_name, action, *params)
            env.command_log.append(f"Res: {result}")
            print(f"Environment Result: {result}")
        except torch.OutOfMemoryError as e:
            err = f"❌ CUDA OOM on task {idx}: {e}"
            print(err)
            env.command_log.append(err)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue
        except Exception as e:
            err = f"❌ Task {idx} failed: {e}"
            print(err)
            env.command_log.append(err)
            continue
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_dir",
        type=str,
        default="/home/yang/Desktop/qwen/manufacturing",
        help="Folder containing image1.jpg ... image23.jpg",
    )
    parser.add_argument(
        "--order_file",
        type=str,
        default="/home/yang/Desktop/qwen/manufacturing/order.txt",
        help="order.txt path",
    )
    args = parser.parse_args()

    tasks = load_tasks_from_order(args.order_file, args.data_dir)

    env = SimEnvironment()
    control_thread = threading.Thread(target=llm_integrated_simulator, args=(env, tasks), daemon=True)
    control_thread.start()

    # 原来的可视化线程保持不变
    env.run_visualization()
