import pygame
import sys
import threading
import time

# --- 配置 ---
SCREEN_WIDTH = 800
SCREEN_HEIGHT = 600
BG_COLOR = (240, 240, 240)
TEXT_COLOR = (50, 50, 50)

# 定义一些预设的地点 (模拟语义地图)
LOCATIONS = {
    "position_1": (100, 100),
    "position_2": (700, 500),
    "station_a": (200, 400),
    "assembly_point": (600, 200)
}

class RobotBase:
    def __init__(self, name, x, y, color):
        self.name = name
        self.x = x
        self.y = y
        self.target_x = x
        self.target_y = y
        self.color = color
        self.status = "Idle" # 当前正在做什么
        self.held_object = None # 手里拿着什么
        self.speed = 2 # 移动速度

    def update(self):
        """简单的平滑移动逻辑 (Skill执行时的动画效果)"""
        if self.x < self.target_x: self.x += self.speed
        if self.x > self.target_x: self.x -= self.speed
        if self.y < self.target_y: self.y += self.speed
        if self.y > self.target_y: self.y -= self.speed
        
        # 如果距离很近，吸附过去
        if abs(self.x - self.target_x) < self.speed and abs(self.y - self.target_y) < self.speed:
            self.x, self.y = self.target_x, self.target_y

    def draw(self, screen, font):
        # 画机器人主体
        pygame.draw.rect(screen, self.color, (self.x, self.y, 50, 50))
        # 画名字
        name_text = font.render(self.name, True, TEXT_COLOR)
        screen.blit(name_text, (self.x, self.y - 20))
        # 画状态 (很重要，可视化LLM的决策结果)
        status_text = font.render(f"[{self.status}]", True, (200, 0, 0))
        screen.blit(status_text, (self.x, self.y + 55))
        
        if self.held_object:
            obj_text = font.render(f"Hold: {self.held_object}", True, (0, 0, 255))
            screen.blit(obj_text, (self.x, self.y + 70))

# --- 具体的机器人实现 (Skill Code) ---

class RobotDog(RobotBase):
    """机器狗：主要技能是移动"""
    def __init__(self):
        super().__init__("Robot Dog", 50, 50, (100, 100, 255)) # 蓝色

    def skill_move_to(self, location_name):
        if location_name in LOCATIONS:
            target = LOCATIONS[location_name]
            self.target_x, self.target_y = target
            self.status = f"Moving to {location_name}"
            return f"Dog is moving to {location_name}..."
        else:
            self.status = "Error: Unknown Loc"
            return "Location not found."

class Humanoid(RobotBase):
    """人形机器人：主要技能是抓取"""
    def __init__(self):
        super().__init__("Humanoid", 350, 250, (100, 255, 100)) # 绿色

    def skill_pick_up(self, item_name):
        self.status = f"Picking up {item_name}..."
        # 模拟抓取耗时
        time.sleep(1) 
        self.held_object = item_name
        self.status = "Idle"
        return f"Humanoid picked up {item_name}."

class RobotArm(RobotBase):
    """机械臂：主要技能是缺陷检测 (通常是固定的，这里假设它处理它所在位置的东西)"""
    def __init__(self):
        super().__init__("Robot Arm", 600, 200, (255, 100, 100)) # 红色

    def skill_detect_defect(self, target_name):
        self.status = f"Inspecting {target_name}..."
        time.sleep(2) # 模拟检测耗时

        keyword_hits = ("defect", "scratch", "crack", "damaged", "缺陷", "划痕", "裂纹", "损坏")
        has_defect = any(token in str(target_name).lower() for token in keyword_hits)
        self.status = "Inspection Complete"
        return f"Inspection done for {target_name}. defect_found={has_defect}"

# --- 环境接口 (LLM Interface) ---

class SimEnvironment:
    def __init__(self):
        self.robots = {
            "robot_dog": RobotDog(),
            "humanoid": Humanoid(),
            "robot_arm": RobotArm()
        }
        self.running = True
        self.command_log = ["System Ready."]

    # 核心接口：这是 LLM 最终调用的函数
    def execute_command(self, robot_name, action, *args):
        robot_key = robot_name.lower().replace(" ", "_")
        
        if robot_key not in self.robots:
            return f"Error: Robot '{robot_name}' not found."
        
        robot = self.robots[robot_key]
        
        # 简单的指令分发 (Skill Selector)
        try:
            if robot_key == "robot_dog" and action == "move_to":
                return robot.skill_move_to(args[0])
            
            elif robot_key == "humanoid" and action == "pick_up":
                return robot.skill_pick_up(args[0])
            
            elif robot_key == "robot_arm" and action == "detect_defect":
                target_name = args[0] if args else "current_object"
                return robot.skill_detect_defect(target_name)
            
            else:
                return f"Error: {robot_name} does not know how to '{action}'."
        except Exception as e:
            return f"Execution Error: {str(e)}"

    def run_visualization(self):
        pygame.init()
        screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption("Robot Skill Environment Interface")
        font = pygame.font.SysFont("Arial", 18)
        log_font = pygame.font.SysFont("Courier New", 14)
        clock = pygame.time.Clock()

        while self.running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False

            # 更新逻辑
            for r in self.robots.values():
                r.update()

            # 绘制
            screen.fill(BG_COLOR)
            
            # 画地标
            for loc_name, pos in LOCATIONS.items():
                pygame.draw.circle(screen, (200, 200, 200), pos, 10)
                loc_text = font.render(loc_name, True, (150, 150, 150))
                screen.blit(loc_text, (pos[0]-20, pos[1]+10))

            # 画机器人
            for r in self.robots.values():
                r.draw(screen, font)

            # 画指令日志
            pygame.draw.rect(screen, (220, 220, 220), (0, SCREEN_HEIGHT-100, SCREEN_WIDTH, 100))
            for i, log in enumerate(self.command_log[-4:]): # 只显示最后4条
                log_surf = log_font.render(f"> {log}", True, (0, 0, 0))
                screen.blit(log_surf, (10, SCREEN_HEIGHT - 90 + i * 20))

            pygame.display.flip()
            clock.tick(60)
        
        pygame.quit()
        sys.exit()

# --- 模拟 LLM 调用的线程 ---
def llm_simulator(env):
    """
    这里模拟你之后接入 LLM 的过程。
    LLM 输出文本 -> 解析成函数调用 -> env.execute_command
    """
    time.sleep(2) # 等待窗口启动
    
    # 模拟指令序列
    test_commands = [
        ("robot_dog", "move_to", "position_1"),
        ("humanoid", "pick_up", "red_apple"),
        ("robot_dog", "move_to", "station_a"),
        ("robot_arm", "detect_defect", "gear_1"),
        ("humanoid", "pick_up", "blue_box"),
        ("robot_dog", "move_to", "assembly_point")
    ]

    for cmd in test_commands:
        time.sleep(3) # 模拟 LLM 思考或用户输入的时间间隔
        
        # 构建日志显示
        cmd_str = f"LLM Input: {cmd}"
        env.command_log.append(cmd_str)
        print(cmd_str)
        
        # 执行接口
        robot = cmd[0]
        action = cmd[1]
        params = cmd[2:]
        
        result = env.execute_command(robot, action, *params)
        env.command_log.append(f"Result: {result}")

# --- 主程序入口 ---
if __name__ == "__main__":
    # 1. 实例化环境
    env = SimEnvironment()
    
    # 2. 启动控制线程 (模拟 LLM)
    # 因为 pygame 需要在主线程运行，所以控制逻辑放在子线程
    control_thread = threading.Thread(target=llm_simulator, args=(env,))
    control_thread.start()
    
    # 3. 启动可视化 (主线程阻塞在这里)
    env.run_visualization()
