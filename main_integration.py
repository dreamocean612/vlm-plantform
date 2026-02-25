import threading
import time
from robot_env import SimEnvironment
from action_analyzer import ActionAnalyzer
from robot_allocator import RobotAllocator
from main_kg_pipeline import ToolAnalyzer
from intent_router import IntentRouter

def llm_integrated_simulator(env):
    env.command_log.append("Loading All AI Modules...")
    print("[System] Loading Vision, KG, Router, and LLM Modules...")
    
    router = IntentRouter()            
    tool_analyzer = ToolAnalyzer()     
    analyzer = ActionAnalyzer()        
    allocator = RobotAllocator()       
    
    time.sleep(2) 
    env.command_log.append("System Ready. Listening...")

    # 注意这里的变化：对于明确的导航任务，我们直接把目标地点写在字典里
    user_tasks = [
        {"instruction": "This thing is too hard.", "image_path": "zaqiang.jpg"},
        {"instruction": "I need you to guide me to the assembly point.", "image_path": "image.jpg", "nav_target": "['assembly_point']"},
        {"instruction": "I need a cutting machine to cut this.", "image_path": "gangguan.jpg"}
    ]

    for task in user_tasks:
        time.sleep(5)
        instruction = task["instruction"]
        image_path = task.get("image_path", "")
        
        print(f"\n=======================================================")
        print(f"Task Input | Voice: '{instruction}' | Image: {image_path}")
        print(f"=======================================================")

        # 【第0层】：多模态意图路由 (现在传入了图片!)
        print("\n[Layer 0: Intent Routing]")
        intent = router.route_intent(instruction, image_path)
        print(f"✅ Intent Detected: {intent}")
        env.command_log.append(f"User: '{instruction[:15]}...'")
        env.command_log.append(f"Intent: {intent}")

        # 根据意图分支
        if intent == "NAVIGATION":
            print("\n[Layer 1: Tool Analysis - SKIPPED]")
            target_tool = "None"
            targets_str = task.get("nav_target", "[]") # 动态获取导航目标，不再硬编码
            enhanced_instruction = instruction 
            
        else:
            print("\n[Layer 1: Tool Analysis]")
            tool_info = tool_analyzer.analyze_required_tool(image_path, instruction)
            target_tool = tool_info.get('name', 'Unknown_Tool')
            print(f"✅ Required Tool Decided: {target_tool}")
            
            targets_str = f"['{target_tool}']"
            enhanced_instruction = f"{instruction}. Please fetch the {target_tool} for the worker."
            env.command_log.append(f"Tool: {target_tool}")

        # 【第二层 & 第三层】：保持不变
        print("\n[Layer 2: Action Parsing]")
        action_plan = analyzer.analyze_intent(enhanced_instruction, targets_str)
        print(f"✅ Action Plan Decided: {action_plan}")

        print("\n[Layer 3: Robot Allocation]")
        final_command = allocator.allocate(action_plan)
        print(f"✅ Allocation Decided: {final_command}")

        robot_name = final_command.get("robot_name", "unknown")
        action = final_command.get("action", "unknown")
        params = final_command.get("params", [])

        env.command_log.append(f"Cmd: {robot_name} -> {action}")
        
        print("\n[Execution Level]")
        result = env.execute_command(robot_name, action, *params)
        env.command_log.append(f"Res: {result}")
        print(f"Environment Result: {result}")

if __name__ == "__main__":
    env = SimEnvironment()
    control_thread = threading.Thread(target=llm_integrated_simulator, args=(env,))
    control_thread.start()
    env.run_visualization()